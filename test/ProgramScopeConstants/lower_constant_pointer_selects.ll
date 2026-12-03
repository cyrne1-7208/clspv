; RUN: clspv-opt %s -o %t.ll --passes=lower-constant-pointer-selects
; RUN: FileCheck %s --check-prefix=CHECK < %t.ll
;
; RUN: clspv-opt %s -module-constants-in-storage-buffer -o %t.sb.ll --passes=lower-constant-pointer-selects
; RUN: FileCheck %s --check-prefix=SB < %t.sb.ll
;
; RUN: clspv-opt %s -constant-args-ubo -o %t.ubo.ll --passes=lower-constant-pointer-selects
; RUN: FileCheck %s --check-prefix=UBO < %t.ubo.ll

target datalayout = "e-p:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024"
target triple = "spirv32-unknown-vulkan"

@b = internal addrspace(2) constant [5 x i32] [i32 1, i32 2, i32 3, i32 4, i32 5], align 4
@c = internal addrspace(2) constant [3 x i32] [i32 6, i32 7, i32 8], align 4

declare void @llvm.memcpy.p1.p2.i32(ptr addrspace(1) noalias nocapture writeonly, ptr addrspace(2) noalias nocapture readonly, i32, i1 immarg)

; Helper returning a module constant should be inlined when feeding a select,
; and removed once dead.
define internal spir_func ptr addrspace(2) @get_b(i32 %i) {
entry:
  %gep = getelementptr inbounds [5 x i32], ptr addrspace(2) @b, i32 0, i32 %i
  ret ptr addrspace(2) %gep
}

; CHECK-NOT: define {{.*}} @get_b
; SB: define internal spir_func ptr addrspace(2) @get_b

; Select with null arm avoids dereferencing null.
define spir_kernel void @test_select_null(ptr addrspace(1) %out, i1 %cmp) {
entry:
  %sel = select i1 %cmp, ptr addrspace(2) @b, ptr addrspace(2) null
  %ld = load i32, ptr addrspace(2) %sel, align 4
  store i32 %ld, ptr addrspace(1) %out, align 4
  ret void
}
; CHECK-LABEL: define spir_kernel void @test_select_null(
; CHECK-NOT: select i1 {{.*}} ptr addrspace(2)
; CHECK-NOT: load i32, ptr addrspace(2) null
; CHECK: load i32, ptr addrspace(2) @b
; CHECK: phi i32 [ %{{.*}}, %{{.*}} ], [ undef, %{{.*}} ]
; SB-LABEL: define spir_kernel void @test_select_null(
; SB: select i1 %cmp, ptr addrspace(2) @b, ptr addrspace(2) null

; Memcpy from select with null arm skips copying on the null branch.
define spir_kernel void @test_memcpy_null(ptr addrspace(1) %out, i1 %cmp) {
entry:
  %sel = select i1 %cmp, ptr addrspace(2) @b, ptr addrspace(2) null
  call void @llvm.memcpy.p1.p2.i32(ptr addrspace(1) %out, ptr addrspace(2) %sel, i32 8, i1 false)
  ret void
}
; CHECK-LABEL: define spir_kernel void @test_memcpy_null(
; CHECK-NOT: select i1 {{.*}} ptr addrspace(2)
; CHECK-NOT: llvm.memcpy{{.*}}ptr addrspace(2) null
; CHECK: call void @llvm.memcpy.p1.p2.i32(ptr addrspace(1) %out, ptr addrspace(2) @b, i32 8, i1 false)

; Constant, undef, and identical-operand selects fold directly without branching.
define spir_kernel void @test_trivial_selects(ptr addrspace(1) %out, ptr addrspace(2) %arg, i1 %cmp) {
entry:
  %s1 = select i1 true, ptr addrspace(2) @b, ptr addrspace(2) %arg
  %s2 = select i1 undef, ptr addrspace(2) null, ptr addrspace(2) @b
  %s3 = select i1 %cmp, ptr addrspace(2) @b, ptr addrspace(2) @b
  %v1 = load i32, ptr addrspace(2) %s1, align 4
  %v2 = load i32, ptr addrspace(2) %s2, align 4
  %v3 = load i32, ptr addrspace(2) %s3, align 4
  %sum0 = add i32 %v1, %v2
  %sum = add i32 %sum0, %v3
  store i32 %sum, ptr addrspace(1) %out, align 4
  ret void
}
; CHECK-LABEL: define spir_kernel void @test_trivial_selects(
; CHECK-NOT: select i1 {{.*}} ptr addrspace(2)
; CHECK-NOT: br i1
; CHECK: load i32, ptr addrspace(2) @b
; CHECK: load i32, ptr addrspace(2) @b
; CHECK: load i32, ptr addrspace(2) @b

; 2-way PHI with branch-local GEPs (including dynamic branch-local index).
define spir_kernel void @test_phi_branch_gep(ptr addrspace(1) %out, ptr addrspace(2) %arg, i1 %cmp, i32 %x) {
entry:
  br i1 %cmp, label %then, label %else
then:
  %idx = add i32 %x, 1
  %g1 = getelementptr inbounds i32, ptr addrspace(2) %arg, i32 %idx
  br label %merge
else:
  %g2 = getelementptr inbounds [5 x i32], ptr addrspace(2) @b, i32 0, i32 2
  br label %merge
merge:
  %p = phi ptr addrspace(2) [ %g1, %then ], [ %g2, %else ]
  %v = load i32, ptr addrspace(2) %p, align 4
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}
; CHECK-LABEL: define spir_kernel void @test_phi_branch_gep(
; CHECK-NOT: phi ptr addrspace(2)
; CHECK-NOT: select i1 {{.*}} ptr addrspace(2)
; CHECK: %idx.phi = phi i32 [ %idx, %then ], [ 0, %else ]
; CHECK: %p.cond = phi i1 [ true, %then ], [ false, %else ]
; CHECK: getelementptr i32, ptr addrspace(2) %arg, i32 %idx.phi
; CHECK: getelementptr inbounds [5 x i32], ptr addrspace(2) @b, i32 0, i32 2
; CHECK: phi i32

; 3-way PHI lowered via i32 tag PHI and 3 branch loads.
define spir_kernel void @test_phi_3way(ptr addrspace(1) %out, ptr addrspace(2) %arg, i32 %sel) {
entry:
  switch i32 %sel, label %dflt [
    i32 0, label %c0
    i32 1, label %c1
  ]
c0:
  br label %merge
c1:
  br label %merge
dflt:
  br label %merge
merge:
  %p = phi ptr addrspace(2) [ %arg, %c0 ], [ @b, %c1 ], [ @c, %dflt ]
  %v = load i32, ptr addrspace(2) %p, align 4
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}
; CHECK-LABEL: define spir_kernel void @test_phi_3way(
; CHECK-NOT: phi ptr addrspace(2)
; CHECK-NOT: select i1 {{.*}} ptr addrspace(2)
; CHECK: %p.tag = phi i32 [ 0, %c0 ], [ 1, %c1 ], [ 2, %dflt ]
; CHECK-DAG: load i32, ptr addrspace(2) %arg
; CHECK-DAG: load i32, ptr addrspace(2) @b
; CHECK-DAG: load i32, ptr addrspace(2) @c

; Branch-local select feeding a PHI (as produced by nested if/else at -O0).
define spir_kernel void @test_phi_branch_select(ptr addrspace(1) %out, ptr addrspace(2) %arg, i1 %c1, i1 %c2) {
entry:
  br i1 %c1, label %then, label %else
then:
  %inner = select i1 %c2, ptr addrspace(2) %arg, ptr addrspace(2) @b
  br label %merge
else:
  br label %merge
merge:
  %p = phi ptr addrspace(2) [ %inner, %then ], [ @c, %else ]
  %v = load i32, ptr addrspace(2) %p, align 4
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}
; CHECK-LABEL: define spir_kernel void @test_phi_branch_select(
; CHECK-NOT: phi ptr addrspace(2)
; CHECK-NOT: select i1 {{.*}} ptr addrspace(2)
; CHECK-DAG: load i32, ptr addrspace(2) %arg
; CHECK-DAG: load i32, ptr addrspace(2) @b
; CHECK-DAG: load i32, ptr addrspace(2) @c

; Select consuming a helper that returns a module constant.
define spir_kernel void @test_ret_helper(ptr addrspace(1) %out, ptr addrspace(2) %arg, i1 %cmp, i32 %i) {
entry:
  %ptr = call spir_func ptr addrspace(2) @get_b(i32 %i)
  %sel = select i1 %cmp, ptr addrspace(2) %arg, ptr addrspace(2) %ptr
  %v = load i32, ptr addrspace(2) %sel, align 4
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}
; CHECK-LABEL: define spir_kernel void @test_ret_helper(
; CHECK-NOT: call spir_func ptr addrspace(2) @get_b
; CHECK-NOT: select i1 {{.*}} ptr addrspace(2)
; CHECK-DAG: load i32, ptr addrspace(2) %arg
; CHECK-DAG: getelementptr inbounds [5 x i32], ptr addrspace(2) @b, i32 0, i32 %i

; Unsupported consumer leaves the PHI unmutated.
define spir_kernel void @test_unsupported_phi(ptr addrspace(1) %out, ptr addrspace(2) %arg, i1 %cmp) {
entry:
  br i1 %cmp, label %then, label %else
then:
  br label %merge
else:
  br label %merge
merge:
  %p = phi ptr addrspace(2) [ %arg, %then ], [ @b, %else ]
  %i = ptrtoint ptr addrspace(2) %p to i32
  store i32 %i, ptr addrspace(1) %out, align 4
  ret void
}
; CHECK-LABEL: define spir_kernel void @test_unsupported_phi(
; CHECK: %p = phi ptr addrspace(2) [ %arg, %then ], [ @b, %else ]
; CHECK-NOT: select i1

; Select between two constant args: untouched by default, lowered under -constant-args-ubo.
define spir_kernel void @test_two_args(ptr addrspace(1) %out, ptr addrspace(2) %a1, ptr addrspace(2) %a2, i1 %cmp) {
entry:
  %sel = select i1 %cmp, ptr addrspace(2) %a1, ptr addrspace(2) %a2
  %v = load i32, ptr addrspace(2) %sel, align 4
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}
; CHECK-LABEL: define spir_kernel void @test_two_args(
; CHECK: %sel = select i1 %cmp, ptr addrspace(2) %a1, ptr addrspace(2) %a2
; UBO-LABEL: define spir_kernel void @test_two_args(
; UBO-NOT: select i1 {{.*}} ptr addrspace(2)
; UBO-DAG: load i32, ptr addrspace(2) %a1
; UBO-DAG: load i32, ptr addrspace(2) %a2
