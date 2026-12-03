// RUN: clspv %target %s -o %t.spv
// RUN: spirv-dis -o %t.spvasm %t.spv
// RUN: FileCheck %s --check-prefixes=CHECK,O2 --implicit-check-not="OpSelect %_ptr_Private" --implicit-check-not="OpPhi %_ptr_Private" < %t.spvasm
// RUN: spirv-val --target-env vulkan1.0 %t.spv
//
// RUN: clspv %target -O0 %s -o %t.o0.spv
// RUN: spirv-dis -o %t.o0.spvasm %t.o0.spv
// RUN: FileCheck %s --check-prefixes=CHECK,O0 --implicit-check-not="OpSelect %_ptr_Private" --implicit-check-not="OpPhi %_ptr_Private" < %t.o0.spvasm
// RUN: spirv-val --target-env vulkan1.0 %t.o0.spv

struct Pair {
  int a;
  int b;
};

static constant int const_array[] = {0, 1, 2, 3};
static constant int b[5] = {1, 2, 3, 4, 5};
static constant int c[3] = {6, 7, 8};
static constant struct Pair const_pair = {10, 20};

__attribute__((noinline)) static void
helper_211(__global int *data, __constant int *c1, __constant int *c2, int x) {
  __constant int *p = (x == 0) ? c1 : c2;
  *data = *p;
}

__attribute__((noinline)) static int foo_1020(constant int *p, size_t x) {
  return p[x];
}

__attribute__((noinline)) static int bar_direct(constant int *p, size_t x) {
  return p[x];
}

__attribute__((noinline)) static constant int *get_b(size_t x) {
  return &b[x];
}

__kernel void test_211(__global int *data, __constant int *const_arg, int x) {
  helper_211(data, const_array, const_arg, x);
}

// Unaffected call site passing two StorageBuffer args keeps OpFunctionCall.
__kernel void test_211_sb_only(__global int *data, __constant int *a1,
                               __constant int *a2, int x) {
  helper_211(data, a1, a2, x);
}

kernel void test_1020(global int *out, constant int *other, int x) {
  size_t gid = get_global_id(0);
  out[gid] = foo_1020(x > 5 ? other : b, gid);
}

kernel void test_two_const(global int *out, int cond, uint x) {
  size_t gid = get_global_id(0);
  out[gid] = foo_1020(cond > 5 ? b : c, x);
}

kernel void test_ifelse_phi(global int *out, constant int *other, int x) {
  size_t gid = get_global_id(0);
  constant int *p;
  if (x > 5) {
    barrier(CLK_LOCAL_MEM_FENCE);
    p = other + gid;
  } else {
    p = b + 2;
  }
  out[gid] = *p;
}

kernel void test_3way_phi(global int *out, constant int *other, int x) {
  size_t gid = get_global_id(0);
  constant int *p;
  if (x == 0) {
    barrier(CLK_LOCAL_MEM_FENCE);
    p = other + gid;
  } else if (x == 1) {
    barrier(CLK_LOCAL_MEM_FENCE);
    p = b + (gid & 3);
  } else {
    p = c + 1;
  }
  out[gid] = *p;
}

kernel void test_ret_helper(global int *out, constant int *other, int x) {
  size_t gid = get_global_id(0);
  constant int *p = (x > 5) ? other : get_b(gid & 3);
  out[gid] = *p;
}

kernel void test_struct_copy(global struct Pair *out, constant struct Pair *in,
                             int cond) {
  constant struct Pair *p = cond > 0 ? in : &const_pair;
  *out = *p;
}

kernel void test_direct_noinline(global int *out, uint x) {
  size_t gid = get_global_id(0);
  out[gid] = bar_direct(b, (size_t)x + gid);
}

// CHECK-DAG: OpEntryPoint GLCompute {{.*}} "test_211"
// CHECK-DAG: OpEntryPoint GLCompute {{.*}} "test_211_sb_only"
// CHECK-DAG: OpEntryPoint GLCompute {{.*}} "test_1020"
// CHECK-DAG: OpEntryPoint GLCompute {{.*}} "test_two_const"
// CHECK-DAG: OpEntryPoint GLCompute {{.*}} "test_ifelse_phi"
// CHECK-DAG: OpEntryPoint GLCompute {{.*}} "test_3way_phi"
// CHECK-DAG: OpEntryPoint GLCompute {{.*}} "test_ret_helper"
// CHECK-DAG: OpEntryPoint GLCompute {{.*}} "test_struct_copy"
// CHECK-DAG: OpEntryPoint GLCompute {{.*}} "test_direct_noinline"
// CHECK-DAG: [[void:%[a-zA-Z0-9_]+]] = OpTypeVoid
// CHECK-DAG: [[uint:%[a-zA-Z0-9_]+]] = OpTypeInt 32 0
// CHECK-DAG: [[ptr_priv_uint:%[a-zA-Z0-9_]+]] = OpTypePointer Private [[uint]]
// CHECK-DAG: [[ptr_sb_uint:%[a-zA-Z0-9_]+]] = OpTypePointer StorageBuffer [[uint]]
// CHECK: OpAccessChain [[ptr_priv_uint]]
// CHECK: OpLoad [[uint]]
// CHECK: OpPhi [[uint]]
// CHECK: OpFunctionCall [[void]]
// CHECK: OpFunctionCall [[uint]]
// O2: OpSelect [[ptr_sb_uint]]
// O0: OpPhi [[ptr_sb_uint]]
