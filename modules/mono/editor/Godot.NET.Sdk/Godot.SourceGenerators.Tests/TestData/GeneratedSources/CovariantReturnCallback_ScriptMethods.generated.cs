using Godot;
using Godot.NativeInterop;

partial class CovariantReturnCallback
{
#pragma warning disable CS0109 // Disable warning about redundant 'new' keyword
    /// <summary>
    /// Cached StringNames for the methods contained in this class, for fast lookup.
    /// </summary>
    public new class MethodName : global::Godot.Control.MethodName {
        /// <summary>
        /// Cached name for the '_MakeCustomTooltip' method.
        /// </summary>
        public new static readonly global::Godot.StringName @_MakeCustomTooltip = "_MakeCustomTooltip";
    }
    /// <summary>
    /// Get the method information for all the methods declared in this class.
    /// This method is used by Godot to register the available methods in the editor.
    /// Do not call this method.
    /// </summary>
    [global::System.ComponentModel.EditorBrowsable(global::System.ComponentModel.EditorBrowsableState.Never)]
    internal new static global::System.Collections.Generic.List<global::Godot.Bridge.MethodInfo> GetGodotMethodList()
    {
        var methods = new global::System.Collections.Generic.List<global::Godot.Bridge.MethodInfo>(1);
        methods.Add(new(name: MethodName.@_MakeCustomTooltip, returnVal: new(type: (global::Godot.Variant.Type)24, name: "", hint: (global::Godot.PropertyHint)0, hintString: "", usage: (global::Godot.PropertyUsageFlags)6, exported: false, className: new global::Godot.StringName("Control")), flags: (global::Godot.MethodFlags)1, arguments: new() { new(type: (global::Godot.Variant.Type)4, name: "forText", hint: (global::Godot.PropertyHint)0, hintString: "", usage: (global::Godot.PropertyUsageFlags)6, exported: false),  }, defaultArguments: null));
        return methods;
    }
    protected internal new static partial class GodotInternal
    {
        public static void GetGodotMethodTrampolines(global::Godot.Bridge.MethodTrampolineCollector collector)
        {
            static godot_variant trampoline_1__MakeCustomTooltip(object godotObject, NativeVariantPtrArgs args, ref godot_variant_call_error callError)
            {
                if (args.Count != 1) {
                    callError = godot_variant_call_error.CreateInvalidArgumentCountError(expected: 1, provided: args.Count);
                    return default;
                }
                var callRet = ((global::Godot.Control)godotObject).@_MakeCustomTooltip(global::Godot.NativeInterop.VariantUtils.ConvertTo<string>(args[0]));
                return global::Godot.NativeInterop.VariantUtils.CreateFrom<global::Godot.GodotObject>(callRet);
            }
            var aux_delegate_1__MakeCustomTooltip = trampoline_1__MakeCustomTooltip;
            collector.TryAdd(new(MethodName.@_MakeCustomTooltip, 1), new(aux_delegate_1__MakeCustomTooltip.Method.MethodHandle.GetFunctionPointer(), isStatic: false));
            collector.TryAdd(new(global::Godot.Control.MethodName.@_MakeCustomTooltip, 1), new(aux_delegate_1__MakeCustomTooltip.Method.MethodHandle.GetFunctionPointer(), isStatic: false));
        }
    }
#pragma warning restore CS0109
}
