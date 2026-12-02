// SPIR-V construction helpers for the preprocessing tests: instruction encoding and small hand-built shaders.

export const SPIRV_MAGIC = 0x07230203;

// Encode a single SPIR-V instruction: (wordCount << 16) | opcode, followed by operands.
export function encodeInst(opcode, ...operands) {
  const wc = 1 + operands.length;
  return [(wc << 16) | opcode, ...operands];
}

// Build a SPIR-V 1.3 binary, the version Godot emits for WebGPU, from instruction words.
export function buildSpirv(bound, instructionWords) {
  const words = [SPIRV_MAGIC, 0x00010300, 0, bound, 0, ...instructionWords];
  const buf = Buffer.alloc(words.length * 4);
  for (let i = 0; i < words.length; i++) {
    buf.writeUInt32LE(words[i] >>> 0, i * 4);
  }
  return buf;
}

// SPIR-V opcodes.
export const Op = {
  Name: 5, Extension: 10, EntryPoint: 15, ExecutionMode: 16, Capability: 17, MemoryModel: 14,
  TypeVoid: 19, TypeBool: 20, TypeInt: 21, TypeFloat: 22, TypeVector: 23, TypeImage: 25,
  TypeSampler: 26, TypeSampledImage: 27, TypeArray: 28, TypeRuntimeArray: 29, TypeStruct: 30, TypePointer: 32,
  TypeFunction: 33, Constant: 43, ConstantComposite: 44, SpecConstantTrue: 48, SpecConstantFalse: 49,
  SpecConstant: 50, SpecConstantComposite: 51, SpecConstantOp: 52,
  Function: 54, FunctionEnd: 56, Variable: 59, Load: 61, Store: 62, AccessChain: 65,
  Decorate: 71, MemberDecorate: 72, CompositeConstruct: 80, CompositeExtract: 81,
  SampledImage: 86, ImageSampleImplicitLod: 87, IAdd: 128,
  Select: 169, IEqual: 170, INotEqual: 171, SLessThan: 177,
  Phi: 245, LoopMerge: 246, SelectionMerge: 247, Label: 248, Branch: 249, BranchConditional: 250, Switch: 251,
  Return: 253, TerminateInvocation: 4416,
};

// SPIR-V opcodes evaluated by OpSpecConstantOp.
export const SpecOp = {
  SNegate: 126, IAdd: 128, ISub: 130, IMul: 132, UDiv: 134, SDiv: 135, UMod: 137, SRem: 138, SMod: 139,
  ShiftRightLogical: 194, ShiftLeftLogical: 196, BitwiseOr: 197, BitwiseXor: 198, BitwiseAnd: 199, Not: 200,
};

// Decoration IDs.
export const Deco = { SpecId: 1, Block: 2, ArrayStride: 6, BuiltIn: 11, Location: 30, Binding: 33, DescriptorSet: 34, Offset: 35 };

// Storage classes.
export const SC = { UniformConstant: 0, Input: 1, Uniform: 2, Output: 3, PushConstant: 9, StorageBuffer: 12 };

export const BuiltIn = { PointCoord: 16 };

// Execution models.
export const ExecModel = { Vertex: 0, Fragment: 4, GLCompute: 5 };

// Encode a string as SPIR-V literal words (null-terminated, padded to 4 bytes).
function encodeString(s) {
  const bytes = Buffer.from(s + "\0", "utf-8");
  const padded = Buffer.alloc(Math.ceil(bytes.length / 4) * 4);
  bytes.copy(padded);
  const words = [];
  for (let i = 0; i < padded.length; i += 4) {
    words.push(padded.readUInt32LE(i));
  }
  return words;
}

// Encode an OpEntryPoint instruction with correct word count.
export function encodeEntryPoint(execModel, funcId, name, ...interfaceVars) {
  const nameWords = encodeString(name);
  const wc = 3 + nameWords.length + interfaceVars.length;
  return [(wc << 16) | Op.EntryPoint, execModel, funcId, ...nameWords, ...interfaceVars];
}

const COMPUTE_PREAMBLE = (main) => [
  ...encodeInst(Op.Capability, 1),
  ...encodeInst(Op.MemoryModel, 0, 1),
  ...encodeEntryPoint(ExecModel.GLCompute, main, "main"),
  ...encodeInst(Op.ExecutionMode, main, 17, 1, 1, 1),
];

// Build a minimal vertex shader that outputs gl_Position.
export function buildMinimalVertexShader() {
  // IDs: 1=void, 2=fn_type, 3=float, 4=vec4, 5=ptr_output_vec4,
  //      6=gl_Position, 7=main, 8=label, 9=const0, 10=const1, 11=constructed
  return buildSpirv(12, [
    ...encodeInst(Op.Capability, 1),
    ...encodeInst(Op.MemoryModel, 0, 1),
    ...encodeEntryPoint(ExecModel.Vertex, 7, "main", 6),
    ...encodeInst(Op.Decorate, 6, Deco.BuiltIn, 0), // Position
    ...encodeInst(Op.TypeVoid, 1),
    ...encodeInst(Op.TypeFunction, 2, 1),
    ...encodeInst(Op.TypeFloat, 3, 32),
    ...encodeInst(Op.TypeVector, 4, 3, 4),
    ...encodeInst(Op.TypePointer, 5, SC.Output, 4),
    ...encodeInst(Op.Variable, 5, 6, SC.Output),
    ...encodeInst(Op.Constant, 3, 9, 0x00000000), // 0.0
    ...encodeInst(Op.Constant, 3, 10, 0x3F800000), // 1.0
    ...encodeInst(Op.Function, 1, 7, 0, 2),
    ...encodeInst(Op.Label, 8),
    ...encodeInst(Op.CompositeConstruct, 4, 11, 9, 9, 9, 10),
    ...encodeInst(Op.Store, 6, 11),
    ...encodeInst(Op.Return),
    ...encodeInst(Op.FunctionEnd),
  ]);
}

// Build a minimal fragment shader with OpTerminateInvocation.
export function buildFragmentWithTerminateInvocation() {
  return buildSpirv(10, [
    ...encodeInst(Op.Capability, 1),
    ...encodeInst(Op.Extension, ...encodeString("SPV_KHR_terminate_invocation")),
    ...encodeInst(Op.MemoryModel, 0, 1),
    ...encodeEntryPoint(ExecModel.Fragment, 5, "main"),
    ...encodeInst(Op.ExecutionMode, 5, 7), // OriginUpperLeft
    ...encodeInst(Op.TypeVoid, 1),
    ...encodeInst(Op.TypeFunction, 2, 1),
    ...encodeInst(Op.Function, 1, 5, 0, 2),
    ...encodeInst(Op.Label, 6),
    ...encodeInst(Op.TerminateInvocation),
    ...encodeInst(Op.FunctionEnd),
  ]);
}

// Build a minimal compute shader.
export function buildMinimalComputeShader() {
  return buildSpirv(8, [
    ...COMPUTE_PREAMBLE(5),
    ...encodeInst(Op.TypeVoid, 1),
    ...encodeInst(Op.TypeFunction, 2, 1),
    ...encodeInst(Op.Function, 1, 5, 0, 2),
    ...encodeInst(Op.Label, 6),
    ...encodeInst(Op.Return),
    ...encodeInst(Op.FunctionEnd),
  ]);
}

// Build a compute shader with push constants.
export function buildComputeWithPushConstants() {
  // IDs: 1=void, 2=fn_type, 3=uint, 4=struct{uint}, 5=ptr_pc,
  //      6=pc_var, 7=main, 8=label, 9=const0, 10=ptr_uint, 11=ac, 12=loaded
  return buildSpirv(13, [
    ...COMPUTE_PREAMBLE(7),
    ...encodeInst(Op.Decorate, 4, Deco.Block),
    ...encodeInst(Op.MemberDecorate, 4, 0, Deco.Offset, 0),
    ...encodeInst(Op.TypeVoid, 1),
    ...encodeInst(Op.TypeFunction, 2, 1),
    ...encodeInst(Op.TypeInt, 3, 32, 0), // uint
    ...encodeInst(Op.TypePointer, 10, SC.PushConstant, 3),
    ...encodeInst(Op.TypeStruct, 4, 3),
    ...encodeInst(Op.TypePointer, 5, SC.PushConstant, 4),
    ...encodeInst(Op.Variable, 5, 6, SC.PushConstant),
    ...encodeInst(Op.Constant, 3, 9, 0),
    ...encodeInst(Op.Function, 1, 7, 0, 2),
    ...encodeInst(Op.Label, 8),
    ...encodeInst(Op.AccessChain, 10, 11, 6, 9),
    ...encodeInst(Op.Load, 3, 12, 11),
    ...encodeInst(Op.Return),
    ...encodeInst(Op.FunctionEnd),
  ]);
}

// Compute shader with optional spec constants a (SpecId 0) and b (SpecId 1) that stores the last value built by
// `values` into a storage buffer. Ordinary operands test folding; specializable operands retain IDs.
// IDs: 3=int, 4=a, 5=b, 14=bool, 16=v2int; `values(id)` returns instructions defining ids 20, 21, ...
export function buildSpecOpStore({ signed = true, a = 10, b = 20, values, specializable = false }) {
  const defs = values(20);
  const result = 20 + defs.length - 1;
  return buildSpirv(40, [
    ...COMPUTE_PREAMBLE(11),
    ...(specializable ? encodeInst(Op.Decorate, 4, Deco.SpecId, 0) : []),
    ...(specializable ? encodeInst(Op.Decorate, 5, Deco.SpecId, 1) : []),
    ...encodeInst(Op.Decorate, 6, Deco.Block),
    ...encodeInst(Op.MemberDecorate, 6, 0, Deco.Offset, 0),
    ...encodeInst(Op.Decorate, 9, Deco.DescriptorSet, 0),
    ...encodeInst(Op.Decorate, 9, Deco.Binding, 0),
    ...encodeInst(Op.TypeVoid, 1),
    ...encodeInst(Op.TypeFunction, 2, 1),
    ...encodeInst(Op.TypeInt, 3, 32, signed ? 1 : 0),
    ...encodeInst(Op.TypeBool, 14),
    ...encodeInst(Op.TypeVector, 16, 3, 2),
    ...encodeInst(specializable ? Op.SpecConstant : Op.Constant, 3, 4, a >>> 0),
    ...encodeInst(specializable ? Op.SpecConstant : Op.Constant, 3, 5, b >>> 0),
    ...encodeInst(Op.TypeStruct, 6, 3),
    ...encodeInst(Op.TypePointer, 7, SC.StorageBuffer, 6),
    ...encodeInst(Op.TypePointer, 8, SC.StorageBuffer, 3),
    ...encodeInst(Op.Variable, 7, 9, SC.StorageBuffer),
    ...encodeInst(Op.Constant, 3, 10, 0),
    ...defs.flat(),
    ...encodeInst(Op.Function, 1, 11, 0, 2),
    ...encodeInst(Op.Label, 12),
    ...encodeInst(Op.AccessChain, 8, 13, 9, 10),
    ...encodeInst(Op.Store, 13, result),
    ...encodeInst(Op.Return),
    ...encodeInst(Op.FunctionEnd),
  ]);
}

// A single OpSpecConstantOp on a and b with an int result.
export const specOp = (opcode, ...args) => (id) => [encodeInst(Op.SpecConstantOp, 3, id, opcode, ...(args.length ? args : [4, 5]))];

// The constant stored by buildSpecOpStore, e.g. "30i", or null.
export function storedValue(wgsl) {
  const m = wgsl.match(/\.\w+ = ([^;]+);/);
  return m ? m[1] : null;
}

// Build a compute shader with a storage buffer at the given binding, optionally written.
export function buildComputeWithStorageBuffer(hasStore = false, binding = 0) {
  // IDs: 1=void, 2=fn_type, 3=uint, 4=struct, 5=ptr_sb, 6=sb_var,
  //      7=main, 8=label, 9=const0, 10=ptr_uint, 11=ac, 12=loaded
  return buildSpirv(13, [
    ...COMPUTE_PREAMBLE(7),
    ...encodeInst(Op.Decorate, 4, Deco.Block),
    ...encodeInst(Op.MemberDecorate, 4, 0, Deco.Offset, 0),
    ...encodeInst(Op.Decorate, 6, Deco.DescriptorSet, 0),
    ...encodeInst(Op.Decorate, 6, Deco.Binding, binding),
    ...encodeInst(Op.TypeVoid, 1),
    ...encodeInst(Op.TypeFunction, 2, 1),
    ...encodeInst(Op.TypeInt, 3, 32, 0),
    ...encodeInst(Op.TypeStruct, 4, 3),
    ...encodeInst(Op.TypePointer, 5, SC.StorageBuffer, 4),
    ...encodeInst(Op.TypePointer, 10, SC.StorageBuffer, 3),
    ...encodeInst(Op.Variable, 5, 6, SC.StorageBuffer),
    ...encodeInst(Op.Constant, 3, 9, 0),
    ...encodeInst(Op.Function, 1, 7, 0, 2),
    ...encodeInst(Op.Label, 8),
    ...encodeInst(Op.AccessChain, 10, 11, 6, 9),
    ...encodeInst(Op.Load, 3, 12, 11),
    ...(hasStore ? encodeInst(Op.Store, 11, 12) : []),
    ...encodeInst(Op.Return),
    ...encodeInst(Op.FunctionEnd),
  ]);
}

// Compute shader declaring a runtime array of samplers, which WebGPU cannot bind.
export function buildComputeWithRuntimeSamplerArray() {
  // IDs: 1=void, 2=fn_type, 3=sampler, 4=runtime array, 5=ptr, 6=var, 7=main, 8=label
  return buildSpirv(9, [
    ...encodeInst(Op.Capability, 1),
    ...encodeInst(Op.Capability, 5302), // RuntimeDescriptorArray
    ...encodeInst(Op.Extension, ...encodeString("SPV_EXT_descriptor_indexing")),
    ...encodeInst(Op.MemoryModel, 0, 1),
    ...encodeEntryPoint(ExecModel.GLCompute, 7, "main"),
    ...encodeInst(Op.ExecutionMode, 7, 17, 1, 1, 1),
    ...encodeInst(Op.Decorate, 6, Deco.DescriptorSet, 0),
    ...encodeInst(Op.Decorate, 6, Deco.Binding, 0),
    ...encodeInst(Op.TypeVoid, 1),
    ...encodeInst(Op.TypeFunction, 2, 1),
    ...encodeInst(Op.TypeSampler, 3),
    ...encodeInst(Op.TypeRuntimeArray, 4, 3),
    ...encodeInst(Op.TypePointer, 5, SC.UniformConstant, 4),
    ...encodeInst(Op.Variable, 5, 6, SC.UniformConstant),
    ...encodeInst(Op.Function, 1, 7, 0, 2),
    ...encodeInst(Op.Label, 8),
    ...encodeInst(Op.Return),
    ...encodeInst(Op.FunctionEnd),
  ]);
}

// Compute shader with a strided UBO array of 32-byte structs (Tint patches 0001/0002/0003/0005/0007).
export function buildComputeWithStridedUboArray({ arrayStride, useSpecCount = false }) {
  return buildSpirv(26, [
    ...COMPUTE_PREAMBLE(18),
    ...(useSpecCount ? encodeInst(Op.Decorate, 8, Deco.SpecId, 0) : []),
    ...encodeInst(Op.MemberDecorate, 6, 0, Deco.Offset, 0),
    ...encodeInst(Op.MemberDecorate, 6, 1, Deco.Offset, 16),
    ...encodeInst(Op.Decorate, 9, Deco.ArrayStride, arrayStride),
    ...encodeInst(Op.Decorate, 10, Deco.Block),
    ...encodeInst(Op.MemberDecorate, 10, 0, Deco.Offset, 0),
    ...encodeInst(Op.Decorate, 13, Deco.DescriptorSet, 0),
    ...encodeInst(Op.Decorate, 13, Deco.Binding, 0),
    ...encodeInst(Op.Decorate, 14, Deco.Block),
    ...encodeInst(Op.MemberDecorate, 14, 0, Deco.Offset, 0),
    ...encodeInst(Op.Decorate, 17, Deco.DescriptorSet, 0),
    ...encodeInst(Op.Decorate, 17, Deco.Binding, 1),
    ...encodeInst(Op.TypeVoid, 1),
    ...encodeInst(Op.TypeFunction, 2, 1),
    ...encodeInst(Op.TypeInt, 3, 32, 0),
    ...encodeInst(Op.TypeFloat, 4, 32),
    ...encodeInst(Op.TypeVector, 5, 4, 4),
    ...encodeInst(Op.TypeStruct, 6, 5, 5), // 32-byte element
    ...encodeInst(Op.Constant, 3, 7, 0),
    ...encodeInst(useSpecCount ? Op.SpecConstant : Op.Constant, 3, 8, 2),
    ...encodeInst(Op.TypeArray, 9, 6, 8),
    ...encodeInst(Op.TypeStruct, 10, 9),
    ...encodeInst(Op.TypePointer, 11, SC.Uniform, 10),
    ...encodeInst(Op.TypePointer, 12, SC.Uniform, 5),
    ...encodeInst(Op.Variable, 11, 13, SC.Uniform),
    ...encodeInst(Op.TypeStruct, 14, 5),
    ...encodeInst(Op.TypePointer, 15, SC.StorageBuffer, 14),
    ...encodeInst(Op.TypePointer, 16, SC.StorageBuffer, 5),
    ...encodeInst(Op.Variable, 15, 17, SC.StorageBuffer),
    ...encodeInst(Op.Function, 1, 18, 0, 2),
    ...encodeInst(Op.Label, 19),
    ...encodeInst(Op.AccessChain, 12, 22, 13, 7, 7, 7),
    ...encodeInst(Op.Load, 5, 23, 22),
    ...encodeInst(Op.AccessChain, 16, 24, 17, 7),
    ...encodeInst(Op.Store, 24, 23),
    ...encodeInst(Op.Return),
    ...encodeInst(Op.FunctionEnd),
  ]);
}

// Fragment shader exercising BuiltIn PointCoord emulation (Tint patch 0011).
export function buildFragmentWithPointCoord(mode = "vector") {
  const body = mode === "component" ? [
    ...encodeInst(Op.AccessChain, 14, 17, 8, 13),
    ...encodeInst(Op.Load, 3, 18, 17),
    ...encodeInst(Op.CompositeConstruct, 5, 19, 18, 18, 10, 11),
    ...encodeInst(Op.Store, 9, 19),
  ] : mode === "unused" ? [
    ...encodeInst(Op.CompositeConstruct, 5, 17, 11, 11, 10, 11),
    ...encodeInst(Op.Store, 9, 17),
  ] : [
    ...encodeInst(Op.Load, 4, 17, 8),
    ...encodeInst(Op.CompositeExtract, 3, 18, 17, 0),
    ...encodeInst(Op.CompositeExtract, 3, 19, 17, 1),
    ...encodeInst(Op.CompositeConstruct, 5, 20, 18, 19, 10, 11),
    ...encodeInst(Op.Store, 9, 20),
  ];
  return buildSpirv(21, [
    ...encodeInst(Op.Capability, 1),
    ...encodeInst(Op.MemoryModel, 0, 1),
    ...encodeEntryPoint(ExecModel.Fragment, 15, "main", 8, 9),
    ...encodeInst(Op.ExecutionMode, 15, 7), // OriginUpperLeft
    ...encodeInst(Op.Decorate, 8, Deco.BuiltIn, BuiltIn.PointCoord),
    ...encodeInst(Op.Decorate, 9, Deco.Location, 0),
    ...encodeInst(Op.TypeVoid, 1),
    ...encodeInst(Op.TypeFunction, 2, 1),
    ...encodeInst(Op.TypeFloat, 3, 32),
    ...encodeInst(Op.TypeVector, 4, 3, 2),
    ...encodeInst(Op.TypeVector, 5, 3, 4),
    ...encodeInst(Op.TypePointer, 6, SC.Input, 4),
    ...encodeInst(Op.TypePointer, 7, SC.Output, 5),
    ...encodeInst(Op.Variable, 6, 8, SC.Input),
    ...encodeInst(Op.Variable, 7, 9, SC.Output),
    ...encodeInst(Op.Constant, 3, 10, 0x00000000),
    ...encodeInst(Op.Constant, 3, 11, 0x3F800000),
    ...(mode === "component" ? [
      ...encodeInst(Op.TypeInt, 12, 32, 0),
      ...encodeInst(Op.Constant, 12, 13, 0),
      ...encodeInst(Op.TypePointer, 14, SC.Input, 3),
    ] : []),
    ...encodeInst(Op.Function, 1, 15, 0, 2),
    ...encodeInst(Op.Label, 16),
    ...body,
    ...encodeInst(Op.Return),
    ...encodeInst(Op.FunctionEnd),
  ]);
}

// Fragment shader breaking out of a loop from inside a switch (Tint patch 0012).
export function buildFragmentWithLoopSwitchExit() {
  return buildSpirv(26, [
    ...encodeInst(Op.Capability, 1),
    ...encodeInst(Op.MemoryModel, 0, 1),
    ...encodeEntryPoint(ExecModel.Fragment, 14, "main", 8),
    ...encodeInst(Op.ExecutionMode, 14, 7), // OriginUpperLeft
    ...encodeInst(Op.Decorate, 8, Deco.Location, 0),
    ...encodeInst(Op.TypeVoid, 1),
    ...encodeInst(Op.TypeFunction, 2, 1),
    ...encodeInst(Op.TypeBool, 3),
    ...encodeInst(Op.TypeInt, 4, 32, 1),
    ...encodeInst(Op.TypeFloat, 5, 32),
    ...encodeInst(Op.TypeVector, 6, 5, 4),
    ...encodeInst(Op.TypePointer, 7, SC.Output, 6),
    ...encodeInst(Op.Variable, 7, 8, SC.Output),
    ...encodeInst(Op.Constant, 4, 9, 0),
    ...encodeInst(Op.Constant, 4, 10, 1),
    ...encodeInst(Op.Constant, 4, 11, 10),
    ...encodeInst(Op.Constant, 5, 12, 0x3F800000),
    ...encodeInst(Op.ConstantComposite, 6, 13, 12, 12, 12, 12),
    ...encodeInst(Op.Function, 1, 14, 0, 2),
    ...encodeInst(Op.Label, 15),
    ...encodeInst(Op.Branch, 16),
    ...encodeInst(Op.Label, 16),
    ...encodeInst(Op.Phi, 4, 17, 9, 15, 24, 23),
    ...encodeInst(Op.SLessThan, 3, 18, 17, 11),
    ...encodeInst(Op.LoopMerge, 25, 23, 0),
    ...encodeInst(Op.BranchConditional, 18, 19, 25),
    ...encodeInst(Op.Label, 19),
    ...encodeInst(Op.SelectionMerge, 22, 0),
    ...encodeInst(Op.Switch, 17, 21, 0, 20),
    ...encodeInst(Op.Label, 20),
    ...encodeInst(Op.Branch, 25),
    ...encodeInst(Op.Label, 21),
    ...encodeInst(Op.Branch, 22),
    ...encodeInst(Op.Label, 22),
    ...encodeInst(Op.Branch, 23),
    ...encodeInst(Op.Label, 23),
    ...encodeInst(Op.IAdd, 4, 24, 17, 10),
    ...encodeInst(Op.Branch, 16),
    ...encodeInst(Op.Label, 25),
    ...encodeInst(Op.Store, 8, 13),
    ...encodeInst(Op.Return),
    ...encodeInst(Op.FunctionEnd),
  ]);
}

// Fragment shader sampling a depth texture without comparison (Tint patch 0012).
export function buildFragmentWithDepthSample({ hinted = false, nearest = false } = {}) {
  return buildSpirv(24, [
    ...encodeInst(Op.Capability, 1),
    ...encodeInst(Op.MemoryModel, 0, 1),
    ...encodeEntryPoint(ExecModel.Fragment, 15, "main", 12),
    ...encodeInst(Op.ExecutionMode, 15, 7), // OriginUpperLeft
    ...(hinted ? encodeInst(Op.Name, 10, ...encodeString("webgpu_depth_source")) : []),
    ...(nearest ? encodeInst(Op.Name, 11, ...encodeString("SAMPLER_NEAREST_CLAMP")) : []),
    ...encodeInst(Op.Decorate, 12, Deco.Location, 0),
    ...encodeInst(Op.Decorate, 10, Deco.DescriptorSet, 0),
    ...encodeInst(Op.Decorate, 10, Deco.Binding, 0),
    ...encodeInst(Op.Decorate, 11, Deco.DescriptorSet, 0),
    ...encodeInst(Op.Decorate, 11, Deco.Binding, 1),
    ...encodeInst(Op.TypeVoid, 1),
    ...encodeInst(Op.TypeFunction, 2, 1),
    ...encodeInst(Op.TypeFloat, 3, 32),
    ...encodeInst(Op.TypeVector, 4, 3, 2),
    ...encodeInst(Op.TypeVector, 5, 3, 4),
    ...encodeInst(Op.TypeImage, 6, 3, 1, hinted ? 0 : 1, 0, 0, 1, 0),
    ...encodeInst(Op.TypeSampler, 7),
    ...encodeInst(Op.TypeSampledImage, 8, 6),
    ...encodeInst(Op.TypePointer, 9, SC.UniformConstant, 6),
    ...encodeInst(Op.Variable, 9, 10, SC.UniformConstant),
    ...encodeInst(Op.TypePointer, 18, SC.UniformConstant, 7),
    ...encodeInst(Op.Variable, 18, 11, SC.UniformConstant),
    ...encodeInst(Op.TypePointer, 19, SC.Output, 5),
    ...encodeInst(Op.Variable, 19, 12, SC.Output),
    ...encodeInst(Op.Constant, 3, 13, 0x3F000000), // 0.5
    ...encodeInst(Op.ConstantComposite, 4, 14, 13, 13),
    ...encodeInst(Op.Function, 1, 15, 0, 2),
    ...encodeInst(Op.Label, 16),
    ...encodeInst(Op.Load, 6, 20, 10),
    ...encodeInst(Op.Load, 7, 21, 11),
    ...encodeInst(Op.SampledImage, 8, 22, 20, 21),
    ...encodeInst(Op.ImageSampleImplicitLod, 5, 23, 22, 14),
    ...encodeInst(Op.Store, 12, 23),
    ...encodeInst(Op.Return),
    ...encodeInst(Op.FunctionEnd),
  ]);
}