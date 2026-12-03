// RUN: clspv %target %s -constant-args-ubo -o %t.spv
// RUN: spirv-dis -o %t.spvasm %t.spv
// RUN: FileCheck %s --implicit-check-not="OpSelect %_ptr_" --implicit-check-not="OpPhi %_ptr_" --implicit-check-not=OpFunctionCall --implicit-check-not=VariablePointers < %t.spvasm
// RUN: spirv-val --target-env vulkan1.0 %t.spv
//
// RUN: clspv %target %s -constant-args-ubo -O0 -o %t.o0.spv
// RUN: spirv-dis -o %t.o0.spvasm %t.o0.spv
// RUN: FileCheck %s --implicit-check-not="OpSelect %_ptr_" --implicit-check-not="OpPhi %_ptr_" --implicit-check-not="OpFunctionCall %v4uint" --implicit-check-not=VariablePointers < %t.o0.spvasm
// RUN: spirv-val --target-env vulkan1.0 %t.o0.spv

static constant int4 b4[3] = {(int4)(1), (int4)(2), (int4)(3)};

__attribute__((noinline)) static int4 foo_ubo(constant int4 *p, size_t x) {
  return p[x];
}

// #1020 + -constant-args-ubo: select between UBO arg and module constant.
kernel void test_1020_ubo(global int4 *out, constant int4 *other, int x) {
  size_t gid = get_global_id(0);
  out[gid] = foo_ubo(x > 5 ? other : b4, gid);
}

// #208 + -constant-args-ubo: select between two Uniform buffer kernel args.
kernel void test_208_ubo(global int4 *out, constant int4 *in1, constant int4 *in2,
                         int x) {
  size_t gid = get_global_id(0);
  out[gid] = foo_ubo(x > 5 ? in1 : in2, gid);
}

// Branch-local GEP PHI under -constant-args-ubo.
kernel void test_phi_ubo(global int4 *out, constant int4 *in1, int x) {
  size_t gid = get_global_id(0);
  constant int4 *p;
  if (x > 5) {
    barrier(CLK_LOCAL_MEM_FENCE);
    p = in1 + gid;
  } else {
    p = b4 + 1;
  }
  out[gid] = *p;
}

// CHECK-DAG: OpEntryPoint GLCompute {{.*}} "test_1020_ubo"
// CHECK-DAG: OpEntryPoint GLCompute {{.*}} "test_208_ubo"
// CHECK-DAG: OpEntryPoint GLCompute {{.*}} "test_phi_ubo"
// CHECK-DAG: [[uint:%[a-zA-Z0-9_]+]] = OpTypeInt 32 0
// CHECK-DAG: [[v4uint:%[a-zA-Z0-9_]+]] = OpTypeVector [[uint]] 4
// CHECK-DAG: [[uint_3:%[a-zA-Z0-9_]+]] = OpConstant [[uint]] 3
// CHECK-DAG: [[arr_v4uint_3:%[a-zA-Z0-9_]+]] = OpTypeArray [[v4uint]] [[uint_3]]
// CHECK-DAG: [[ptr_priv_arr:%[a-zA-Z0-9_]+]] = OpTypePointer Private [[arr_v4uint_3]]
// CHECK-DAG: [[ptr_priv_v4uint:%[a-zA-Z0-9_]+]] = OpTypePointer Private [[v4uint]]
// CHECK-DAG: [[ptr_ubo_v4uint:%[a-zA-Z0-9_]+]] = OpTypePointer Uniform [[v4uint]]
// CHECK-DAG: [[b4_var:%[a-zA-Z0-9_]+]] = OpVariable [[ptr_priv_arr]] Private
// CHECK: OpAccessChain [[ptr_priv_v4uint]] [[b4_var]]
// CHECK: OpLoad [[v4uint]]
// CHECK: OpAccessChain [[ptr_ubo_v4uint]]
// CHECK: OpLoad [[v4uint]]
// CHECK: OpPhi [[v4uint]]
