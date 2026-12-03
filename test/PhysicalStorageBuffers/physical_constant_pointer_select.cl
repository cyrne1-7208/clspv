// RUN: clspv -arch=spirv64 -physical-storage-buffers %s -o %t.spv
// RUN: spirv-dis -o %t.spvasm %t.spv
// RUN: FileCheck %s --implicit-check-not="OpSelect %_ptr_" --implicit-check-not="OpPhi %_ptr_" --implicit-check-not=OpFunctionCall < %t.spvasm
// RUN: spirv-val --target-env vulkan1.0 %t.spv
//
// RUN: clspv -arch=spirv64 -physical-storage-buffers -O0 %s -o %t.o0.spv
// RUN: spirv-dis -o %t.o0.spvasm %t.o0.spv
// RUN: FileCheck %s --implicit-check-not="OpSelect %_ptr_" --implicit-check-not="OpPhi %_ptr_" --implicit-check-not="OpFunctionCall %uint" < %t.o0.spvasm
// RUN: spirv-val --target-env vulkan1.0 %t.o0.spv

static constant int b[5] = {1, 2, 3, 4, 5};

__attribute__((noinline)) static int foo(constant int *p, size_t x) {
  return p[x];
}

kernel void test_1020(global int *out, constant int *other, int x) {
  size_t gid = get_global_id(0);
  out[gid] = foo(x > 5 ? other : b, gid);
}

kernel void test_ifelse_phi(global int *out, constant int *other, int x) {
  size_t gid = get_global_id(0);
  constant int *p;
  if (x > 5) {
    barrier(CLK_LOCAL_MEM_FENCE);
    p = other;
  } else {
    p = b;
  }
  out[gid] = foo(p, gid);
}

kernel void test_ifelse_gep_phi(global int *out, constant int *other, int x) {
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

// CHECK-DAG: OpEntryPoint GLCompute {{.*}} "test_1020"
// CHECK-DAG: OpEntryPoint GLCompute {{.*}} "test_ifelse_phi"
// CHECK-DAG: OpEntryPoint GLCompute {{.*}} "test_ifelse_gep_phi"
// CHECK-DAG: [[uint:%[a-zA-Z0-9_]+]] = OpTypeInt 32 0
// CHECK-DAG: [[uint_5:%[a-zA-Z0-9_]+]] = OpConstant [[uint]] 5
// CHECK-DAG: [[arr_uint_5:%[a-zA-Z0-9_]+]] = OpTypeArray [[uint]] [[uint_5]]
// CHECK-DAG: [[ptr_priv_arr:%[a-zA-Z0-9_]+]] = OpTypePointer Private [[arr_uint_5]]
// CHECK-DAG: [[ptr_priv_uint:%[a-zA-Z0-9_]+]] = OpTypePointer Private [[uint]]
// CHECK-DAG: [[ptr_psb_uint:%[a-zA-Z0-9_]+]] = OpTypePointer PhysicalStorageBuffer [[uint]]
// CHECK-DAG: [[b_var:%[a-zA-Z0-9_]+]] = OpVariable [[ptr_priv_arr]] Private
// CHECK: OpAccessChain [[ptr_priv_uint]] [[b_var]]
// CHECK: OpLoad [[uint]]
// CHECK: OpConvertUToPtr [[ptr_psb_uint]]
// CHECK: OpLoad [[uint]]
// CHECK: OpPhi [[uint]]
