// Copyright 2026 The Clspv Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "LowerConstantPointerSelectsPass.h"

#include "BitcastUtils.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"

#include "clspv/AddressSpace.h"
#include "clspv/Option.h"

#define DEBUG_TYPE "lower-constant-pointer-selects"

using namespace llvm;

namespace {

bool isConstantPtrType(const Type *Ty) {
  return Ty && Ty->isPointerTy() &&
         Ty->getPointerAddressSpace() == clspv::AddressSpace::Constant;
}

bool isConstantPtr(const Value *V) {
  return V && isConstantPtrType(V->getType());
}

template <typename PredFn>
bool anyAncestorMatch(Value *Root, bool FollowCalls, PredFn &&Pred) {
  SmallVector<Value *, 16> Worklist{Root};
  SmallPtrSet<const Value *, 32> Visited;
  while (!Worklist.empty()) {
    Value *Cur = Worklist.pop_back_val();
    if (!Cur || !Visited.insert(Cur).second) {
      continue;
    }
    if (Pred(Cur)) {
      return true;
    }
    if (auto *Arg = dyn_cast<Argument>(Cur)) {
      Function *F = Arg->getParent();
      if (FollowCalls && F->getCallingConv() != CallingConv::SPIR_KERNEL) {
        for (User *U : F->users()) {
          if (auto *CB = dyn_cast<CallBase>(U)) {
            if (CB->getCalledFunction() == F &&
                Arg->getArgNo() < CB->arg_size()) {
              Worklist.push_back(CB->getArgOperand(Arg->getArgNo()));
            }
          }
        }
      }
    } else if (auto *CB = dyn_cast<CallBase>(Cur)) {
      Function *Callee = CB->getCalledFunction();
      if (FollowCalls && Callee && !Callee->isDeclaration() &&
          isConstantPtrType(Callee->getReturnType())) {
        for (BasicBlock &CBB : *Callee) {
          if (auto *RI = dyn_cast<ReturnInst>(CBB.getTerminator())) {
            Worklist.push_back(RI->getReturnValue());
          }
        }
      }
    } else if (auto *GEP = dyn_cast<GEPOperator>(Cur)) {
      Worklist.push_back(GEP->getPointerOperand());
    } else if (auto *Sel = dyn_cast<SelectInst>(Cur)) {
      Worklist.push_back(Sel->getTrueValue());
      Worklist.push_back(Sel->getFalseValue());
    } else if (auto *Phi = dyn_cast<PHINode>(Cur)) {
      for (Value *Inc : Phi->incoming_values()) {
        Worklist.push_back(Inc);
      }
    }
  }
  return false;
}

bool referencesModuleConstant(Value *V) {
  return anyAncestorMatch(V, true, [](Value *Cur) {
    return isa<GlobalVariable>(Cur) && isConstantPtr(Cur);
  });
}

bool needsLowering(Instruction *I) {
  if (!isConstantPtr(I) || (!isa<SelectInst>(I) && !isa<PHINode>(I))) {
    return false;
  }
  if (clspv::Option::ConstantArgsInUniformBuffer()) {
    return true;
  }
  return !clspv::Option::ModuleConstantsInStorageBuffer() &&
         referencesModuleConstant(I);
}

bool derivesFromIncompatible(Value *V) {
  return anyAncestorMatch(V, false, [](Value *Cur) {
    auto *I = dyn_cast<Instruction>(Cur);
    return I && needsLowering(I);
  });
}

bool feedsIncompatibleSelectOrPhi(Value *V) {
  SmallVector<Value *, 8> Worklist{V};
  SmallPtrSet<const Value *, 16> Visited;
  while (!Worklist.empty()) {
    Value *Cur = Worklist.pop_back_val();
    if (!Visited.insert(Cur).second) {
      continue;
    }
    for (User *U : Cur->users()) {
      auto *UI = dyn_cast<Instruction>(U);
      if (!UI) {
        continue;
      }
      if (needsLowering(UI)) {
        return true;
      }
      if (isa<GetElementPtrInst>(UI) || isa<SelectInst>(UI) ||
          isa<PHINode>(UI)) {
        Worklist.push_back(UI);
      }
    }
  }
  return false;
}

bool calleeArgNeedsInlining(CallInst *CI, unsigned Idx) {
  Function *Callee = CI->getCalledFunction();
  if (Idx >= Callee->arg_size()) {
    return false;
  }
  if (!clspv::Option::ConstantArgsInUniformBuffer() &&
      !referencesModuleConstant(CI->getArgOperand(Idx))) {
    return false;
  }
  Argument *Param = Callee->getArg(Idx);
  for (BasicBlock &BB : *Callee) {
    for (Instruction &I : BB) {
      if (isConstantPtr(&I) && (isa<SelectInst>(&I) || isa<PHINode>(&I)) &&
          anyAncestorMatch(&I, false, [&](Value *X) { return X == Param; })) {
        return true;
      }
    }
  }
  return false;
}

bool inlineRequiredCalls(Module &M) {
  bool AnyChanged = false;
  SmallPtrSet<Function *, 8> InlinedCallees;
  bool Changed = true;
  while (Changed) {
    Changed = false;
    SmallVector<CallInst *, 16> Calls;
    for (Function &F : M) {
      if (F.isDeclaration()) {
        continue;
      }
      for (BasicBlock &BB : F) {
        for (Instruction &I : BB) {
          auto *CI = dyn_cast<CallInst>(&I);
          Function *Callee = CI ? CI->getCalledFunction() : nullptr;
          if (!Callee || Callee->isDeclaration() || Callee == &F) {
            continue;
          }
          bool Inline = false;
          if (isConstantPtrType(Callee->getReturnType())) {
            if (clspv::Option::ConstantArgsInUniformBuffer() ||
                referencesModuleConstant(CI)) {
              Inline = feedsIncompatibleSelectOrPhi(CI);
            }
            for (BasicBlock &CBB : *Callee) {
              if (Inline) {
                break;
              }
              if (auto *RI = dyn_cast<ReturnInst>(CBB.getTerminator())) {
                Inline |= derivesFromIncompatible(RI->getReturnValue());
              }
            }
          }
          for (unsigned i = 0; !Inline && i < CI->arg_size(); ++i) {
            if (isConstantPtr(CI->getArgOperand(i))) {
              Inline = derivesFromIncompatible(CI->getArgOperand(i)) ||
                       calleeArgNeedsInlining(CI, i);
            }
          }
          if (Inline) {
            Calls.push_back(CI);
          }
        }
      }
    }
    for (CallInst *CI : Calls) {
      Function *Callee = CI->getCalledFunction();
      InlineFunctionInfo IFI;
      if (InlineFunction(*CI, IFI, false, nullptr, false).isSuccess()) {
        InlinedCallees.insert(Callee);
        Changed = true;
        AnyChanged = true;
      }
    }
  }

  // Clean up non-kernel callees rendered dead by inlining above so they are
  // not needlessly processed below.
  bool Erased = true;
  while (Erased) {
    Erased = false;
    SmallVector<Function *, 8> DeadFuncs;
    for (Function *F : InlinedCallees) {
      if (F->getCallingConv() == CallingConv::SPIR_KERNEL) {
        continue;
      }
      F->removeDeadConstantUsers();
      if (F->use_empty()) {
        DeadFuncs.push_back(F);
      }
    }
    for (Function *F : DeadFuncs) {
      InlinedCallees.erase(F);
      F->eraseFromParent();
      Erased = true;
    }
  }

  return AnyChanged;
}

bool isSupportedConsumer(Instruction *C,
                         const SmallPtrSetImpl<const Value *> &FwdSet) {
  if (auto *LI = dyn_cast<LoadInst>(C)) {
    return FwdSet.count(LI->getPointerOperand()) &&
           !LI->getType()->isPointerTy();
  }
  if (auto *MTI = dyn_cast<MemTransferInst>(C)) {
    return FwdSet.count(MTI->getRawSource()) &&
           !FwdSet.count(MTI->getRawDest());
  }
  return false;
}

bool hasOnlySupportedConsumers(Instruction *Root) {
  SmallPtrSet<const Value *, 32> FwdSet{Root};
  SmallVector<Instruction *, 16> Worklist{Root};
  while (!Worklist.empty()) {
    Instruction *Cur = Worklist.pop_back_val();
    for (User *U : Cur->users()) {
      auto *UI = dyn_cast<Instruction>(U);
      if (!UI) {
        return false;
      }
      if (isa<GetElementPtrInst>(UI) || isa<SelectInst>(UI) ||
          isa<PHINode>(UI)) {
        if (FwdSet.insert(UI).second) {
          Worklist.push_back(UI);
        }
      } else if (!isSupportedConsumer(UI, FwdSet)) {
        return false;
      }
    }
  }
  return true;
}

bool dominatesMerge(const Value *V, const BasicBlock *MergeBB,
                    const DominatorTree &DT) {
  const auto *I = dyn_cast<Instruction>(V);
  return !I ||
         (I->getParent() != MergeBB && DT.dominates(I->getParent(), MergeBB));
}

bool canMaterializeAtMerge(Value *V, const BasicBlock *MergeBB,
                           const DominatorTree &DT,
                           DenseMap<const Value *, uint8_t> &State) {
  if (dominatesMerge(V, MergeBB, DT)) {
    return true;
  }
  auto [It, Inserted] = State.try_emplace(V, 1);
  if (!Inserted) {
    return It->second == 2;
  }
  bool Ok = false;
  if (auto *ITP = dyn_cast<IntToPtrInst>(V)) {
    Ok = ITP->getOperand(0)->getType()->isIntegerTy();
  } else if (auto *GEP = dyn_cast<GetElementPtrInst>(V)) {
    Ok = canMaterializeAtMerge(GEP->getPointerOperand(), MergeBB, DT, State);
    for (Value *Idx : GEP->indices()) {
      Ok &= Idx->getType()->isIntegerTy();
    }
  } else if (auto *Sel = dyn_cast<SelectInst>(V)) {
    Ok = Sel->getCondition()->getType()->isIntegerTy(1) &&
         canMaterializeAtMerge(Sel->getTrueValue(), MergeBB, DT, State) &&
         canMaterializeAtMerge(Sel->getFalseValue(), MergeBB, DT, State);
  }
  State[V] = Ok ? 2 : 1;
  return Ok;
}

Value *materializeAtMerge(Value *V, Value *UV, PHINode *Phi,
                          BasicBlock::iterator InsertPt,
                          const DominatorTree &DT,
                          DenseMap<Value *, Value *> &MatMap,
                          SmallVectorImpl<Instruction *> &Dead,
                          SmallPtrSetImpl<Instruction *> &DeadSet) {
  BasicBlock *MergeBB = Phi->getParent();
  if (dominatesMerge(V, MergeBB, DT)) {
    return V;
  }
  if (Value *Cached = MatMap.lookup(V)) {
    return Cached;
  }

  auto materializeScalar = [&](Value *Scalar) -> Value * {
    if (dominatesMerge(Scalar, MergeBB, DT)) {
      return Scalar;
    }
    if (Value *Cached = MatMap.lookup(Scalar)) {
      return Cached;
    }
    PHINode *ScalarPhi =
        PHINode::Create(Scalar->getType(), Phi->getNumIncomingValues(),
                        Scalar->getName() + ".phi", Phi->getIterator());
    Value *Zero = Constant::getNullValue(Scalar->getType());
    for (unsigned i = 0; i < Phi->getNumIncomingValues(); ++i) {
      ScalarPhi->addIncoming(Phi->getIncomingValue(i) == UV ? Scalar : Zero,
                             Phi->getIncomingBlock(i));
    }
    return MatMap[Scalar] = ScalarPhi;
  };

  if (auto *ITP = dyn_cast<IntToPtrInst>(V)) {
    // PhysicalStorageBuffers pointer args can have their inttoptr sunk into
    // a predecessor branch; sink it into MergeBB with a scalar address PHI.
    Value *Addr = materializeScalar(ITP->getOperand(0));
    auto *NewITP = CastInst::Create(Instruction::IntToPtr, Addr, ITP->getType(),
                                    ITP->getName() + ".sink", InsertPt);
    NewITP->copyMetadata(*ITP);
    if (DeadSet.insert(ITP).second) {
      Dead.push_back(ITP);
    }
    return MatMap[V] = NewITP;
  }

  if (auto *Sel = dyn_cast<SelectInst>(V)) {
    Value *Cond = materializeScalar(Sel->getCondition());
    Value *TV = materializeAtMerge(Sel->getTrueValue(), UV, Phi, InsertPt, DT,
                                   MatMap, Dead, DeadSet);
    Value *FV = materializeAtMerge(Sel->getFalseValue(), UV, Phi, InsertPt, DT,
                                   MatMap, Dead, DeadSet);
    auto *NewSel =
        SelectInst::Create(Cond, TV, FV, Sel->getName() + ".sink", InsertPt);
    if (DeadSet.insert(Sel).second) {
      Dead.push_back(Sel);
    }
    return MatMap[V] = NewSel;
  }

  auto *GEP = cast<GetElementPtrInst>(V);
  Value *Base = materializeAtMerge(GEP->getPointerOperand(), UV, Phi, InsertPt,
                                   DT, MatMap, Dead, DeadSet);
  SmallVector<Value *, 4> Idxs;
  bool AllDominated = (Base == GEP->getPointerOperand());
  for (Value *Idx : GEP->indices()) {
    Value *MatIdx = materializeScalar(Idx);
    AllDominated &= (MatIdx == Idx);
    Idxs.push_back(MatIdx);
  }
  auto *NewGEP =
      GetElementPtrInst::Create(GEP->getSourceElementType(), Base, Idxs,
                                GEP->getName() + ".sink", InsertPt);
  if (AllDominated && GEP->isInBounds()) {
    NewGEP->setIsInBounds(true);
  }
  if (DeadSet.insert(GEP).second) {
    Dead.push_back(GEP);
  }
  return MatMap[V] = NewGEP;
}

bool convertAcyclicPhi(PHINode *Phi, const DominatorTree &DT) {
  if (!hasOnlySupportedConsumers(Phi)) {
    return false;
  }

  BasicBlock *MergeBB = Phi->getParent();
  SmallVector<Value *, 4> UniqueVals;
  DenseMap<Value *, unsigned> ValToIdx;
  for (Value *Inc : Phi->incoming_values()) {
    if (Inc == Phi) {
      return false;
    }
    DenseMap<const Value *, uint8_t> State;
    if (!canMaterializeAtMerge(Inc, MergeBB, DT, State)) {
      return false;
    }
    auto [It, Inserted] = ValToIdx.try_emplace(Inc, UniqueVals.size());
    if (Inserted) {
      UniqueVals.push_back(Inc);
    }
  }
  if (UniqueVals.empty()) {
    return false;
  }

  BasicBlock::iterator InsertPt = MergeBB->getFirstNonPHIIt();
  SmallVector<Instruction *, 4> Dead;
  SmallPtrSet<Instruction *, 4> DeadSet;
  SmallVector<Value *, 4> MatVals;
  for (Value *UV : UniqueVals) {
    DenseMap<Value *, Value *> MatMap;
    MatVals.push_back(
        materializeAtMerge(UV, UV, Phi, InsertPt, DT, MatMap, Dead, DeadSet));
  }

  Value *Res = MatVals[0];
  LLVMContext &Ctx = MergeBB->getContext();
  if (UniqueVals.size() == 2) {
    PHINode *CondPhi =
        PHINode::Create(Type::getInt1Ty(Ctx), Phi->getNumIncomingValues(),
                        Phi->getName() + ".cond", Phi->getIterator());
    for (unsigned i = 0; i < Phi->getNumIncomingValues(); ++i) {
      CondPhi->addIncoming(
          ConstantInt::getBool(Ctx, Phi->getIncomingValue(i) == UniqueVals[0]),
          Phi->getIncomingBlock(i));
    }
    Res = SelectInst::Create(CondPhi, MatVals[0], MatVals[1],
                             Phi->getName() + ".sel", InsertPt);
  } else if (UniqueVals.size() > 2) {
    Type *TagTy = Type::getInt32Ty(Ctx);
    PHINode *TagPhi =
        PHINode::Create(TagTy, Phi->getNumIncomingValues(),
                        Phi->getName() + ".tag", Phi->getIterator());
    for (unsigned i = 0; i < Phi->getNumIncomingValues(); ++i) {
      TagPhi->addIncoming(
          ConstantInt::get(TagTy, ValToIdx[Phi->getIncomingValue(i)]),
          Phi->getIncomingBlock(i));
    }
    for (unsigned k = 1; k < MatVals.size(); ++k) {
      auto *Cmp =
          new ICmpInst(InsertPt, ICmpInst::ICMP_EQ, TagPhi,
                       ConstantInt::get(TagTy, k), Phi->getName() + ".cmp");
      Res = SelectInst::Create(Cmp, MatVals[k], Res, Phi->getName() + ".sel",
                               InsertPt);
    }
  }

  Phi->replaceAllUsesWith(Res);
  Phi->eraseFromParent();

  bool Erased = true;
  while (Erased) {
    Erased = false;
    SmallVector<Instruction *, 4> Remaining;
    for (Instruction *I : Dead) {
      if (I->use_empty()) {
        I->eraseFromParent();
        Erased = true;
      } else {
        Remaining.push_back(I);
      }
    }
    Dead = std::move(Remaining);
  }
  return true;
}

bool eliminateSelect(SelectInst *Sel) {
  Value *Cond = Sel->getCondition();
  Value *TV = Sel->getTrueValue();
  Value *FV = Sel->getFalseValue();
  if (auto *CI = dyn_cast<ConstantInt>(Cond)) {
    Sel->replaceAllUsesWith(CI->isOne() ? TV : FV);
    Sel->eraseFromParent();
    return true;
  }
  if (isa<UndefValue>(Cond)) {
    const Value *TRoot = getUnderlyingObject(TV);
    Value *Chosen =
        (isa<ConstantPointerNull>(TRoot) || isa<UndefValue>(TRoot)) ? FV : TV;
    Sel->replaceAllUsesWith(Chosen);
    Sel->eraseFromParent();
    return true;
  }
  if (TV == FV) {
    Sel->replaceAllUsesWith(TV);
    Sel->eraseFromParent();
    return true;
  }

  SmallPtrSet<const Value *, 32> FwdSet{Sel};
  SmallVector<Instruction *, 16> FwdOrder, Consumers, Worklist{Sel};
  SmallPtrSet<Instruction *, 16> ConsumerSet;
  while (!Worklist.empty()) {
    Instruction *Cur = Worklist.pop_back_val();
    for (User *U : Cur->users()) {
      auto *UI = dyn_cast<Instruction>(U);
      if (!UI) {
        return false;
      }
      if (isa<GetElementPtrInst>(UI)) {
        if (FwdSet.insert(UI).second) {
          FwdOrder.push_back(UI);
          Worklist.push_back(UI);
        }
      } else if (ConsumerSet.insert(UI).second) {
        Consumers.push_back(UI);
      }
    }
  }

  for (Instruction *C : Consumers) {
    if (!isSupportedConsumer(C, FwdSet)) {
      return false;
    }
  }

  auto collectSlice = [&](auto &Self, Instruction *Cur,
                          SmallPtrSetImpl<Instruction *> &Vis,
                          SmallVectorImpl<Instruction *> &Out) -> void {
    if (Cur == Sel || !FwdSet.count(Cur) || !Vis.insert(Cur).second) {
      return;
    }
    for (Value *Op : Cur->operands()) {
      if (auto *OpI = dyn_cast<Instruction>(Op)) {
        Self(Self, OpI, Vis, Out);
      }
    }
    Out.push_back(Cur);
  };

  for (Instruction *C : Consumers) {
    SmallVector<Instruction *, 8> Slice;
    SmallPtrSet<Instruction *, 16> Visited;
    for (Value *Op : C->operands()) {
      if (auto *OpI = dyn_cast<Instruction>(Op)) {
        collectSlice(collectSlice, OpI, Visited, Slice);
      }
    }

    Instruction *ThenTerm = nullptr, *ElseTerm = nullptr;
    SplitBlockAndInsertIfThenElse(Cond, C, &ThenTerm, &ElseTerm);

    auto emitArm = [&](Value *Base, Instruction *Term) -> Value * {
      const Value *Root = getUnderlyingObject(Base);
      if (isa<ConstantPointerNull>(Root) || isa<UndefValue>(Root)) {
        return C->getType()->isVoidTy() ? nullptr
                                        : UndefValue::get(C->getType());
      }
      DenseMap<Value *, Value *> VMap;
      VMap[Sel] = Base;
      for (Instruction *Orig : Slice) {
        Instruction *Clone = Orig->clone();
        for (Use &U : Clone->operands()) {
          if (Value *M = VMap.lookup(U.get())) {
            U.set(M);
          }
        }
        Clone->insertBefore(Term->getIterator());
        VMap[Orig] = Clone;
      }
      Instruction *CloneC = C->clone();
      for (Use &U : CloneC->operands()) {
        if (Value *M = VMap.lookup(U.get())) {
          U.set(M);
        }
      }
      CloneC->insertBefore(Term->getIterator());
      return CloneC;
    };

    Value *TVVal = emitArm(TV, ThenTerm);
    Value *FVVal = emitArm(FV, ElseTerm);
    if (!C->getType()->isVoidTy()) {
      PHINode *Merge = PHINode::Create(C->getType(), 2, "", C->getIterator());
      Merge->addIncoming(TVVal, ThenTerm->getParent());
      Merge->addIncoming(FVVal, ElseTerm->getParent());
      C->replaceAllUsesWith(Merge);
    }
    C->eraseFromParent();
  }

  for (auto It = FwdOrder.rbegin(); It != FwdOrder.rend(); ++It) {
    if ((*It)->use_empty()) {
      (*It)->eraseFromParent();
    }
  }
  if (Sel->use_empty()) {
    Sel->eraseFromParent();
  }
  return true;
}

bool runOnFunction(Function &F) {
  if (F.isDeclaration()) {
    return false;
  }
  bool HasPhi = false;
  bool HasSelect = false;
  for (BasicBlock &BB : F) {
    for (Instruction &I : BB) {
      if (needsLowering(&I)) {
        HasPhi |= isa<PHINode>(&I);
        HasSelect |= isa<SelectInst>(&I);
      }
    }
  }
  if (!HasPhi && !HasSelect) {
    return false;
  }

  bool Changed = BitcastUtils::RemoveCstExprFromFunction(&F);
  if (HasPhi) {
    DominatorTree DT(F);
    ReversePostOrderTraversal<Function *> RPOT(&F);
    for (BasicBlock *BB : RPOT) {
      for (PHINode &Phi : llvm::make_early_inc_range(BB->phis())) {
        if (needsLowering(&Phi) ||
            (isConstantPtr(&Phi) && feedsIncompatibleSelectOrPhi(&Phi))) {
          Changed |= convertAcyclicPhi(&Phi, DT);
        }
      }
    }
  }

  // Collect selects in RPO and eliminate in reverse so downstream selects are
  // resolved before their inputs.
  SmallVector<SelectInst *, 16> Selects;
  ReversePostOrderTraversal<Function *> RPOT(&F);
  for (BasicBlock *BB : RPOT) {
    for (Instruction &I : *BB) {
      if (auto *Sel = dyn_cast<SelectInst>(&I)) {
        if (needsLowering(Sel)) {
          Selects.push_back(Sel);
        }
      }
    }
  }
  for (auto It = Selects.rbegin(); It != Selects.rend(); ++It) {
    Changed |= eliminateSelect(*It);
  }

  return Changed;
}

} // namespace

PreservedAnalyses
clspv::LowerConstantPointerSelectsPass::run(Module &M,
                                            ModuleAnalysisManager &) {
  if (clspv::Option::ModuleConstantsInStorageBuffer() &&
      !clspv::Option::ConstantArgsInUniformBuffer()) {
    return PreservedAnalyses::all();
  }

  bool Changed = inlineRequiredCalls(M);
  for (Function &F : M) {
    Changed |= runOnFunction(F);
  }

  return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}
