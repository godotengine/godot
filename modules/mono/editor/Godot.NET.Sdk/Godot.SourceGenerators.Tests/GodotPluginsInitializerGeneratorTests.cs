using System;
using System.Collections.Immutable;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Loader;
using System.Threading;
using System.Threading.Tasks;
using Godot.Bridge;
using Godot.NativeInterop;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Xunit;

namespace Godot.SourceGenerators.Tests;

// 2dog: hosts in other assemblies take the plugins initializer from the generated, replaceable TwoDogWebBoot.
public class GodotPluginsInitializerGeneratorTests
{
    private static async Task<(ImmutableArray<string> Generated, Compilation Output)> RunAsync(bool allowUnsafe,
        string source = "")
    {
        var references = await Constants.Net100.ResolveAsync(LanguageNames.CSharp, CancellationToken.None);
        var compilation = CSharpCompilation.Create("Game",
            new[] { CSharpSyntaxTree.ParseText(source) },
            references.Add(MetadataReference.CreateFromFile(Constants.GodotSharpAssembly.Location)),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary, allowUnsafe: allowUnsafe));

        GeneratorDriver driver = CSharpGeneratorDriver.Create(new GodotPluginsInitializerGenerator());
        driver = driver.RunGeneratorsAndUpdateCompilation(compilation, out var output, out _);
        var generated = driver.GetRunResult().GeneratedTrees
            .Select(tree => System.IO.Path.GetFileName(tree.FilePath))
            .ToImmutableArray();
        return (generated, output);
    }

    private static void AssertNoErrors(Compilation output)
    {
        Assert.Empty(output.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));
    }

    [Fact]
    public async Task GeneratesTwoDogWebBoot()
    {
        var (generated, output) = await RunAsync(allowUnsafe: true);

        Assert.Contains("TwoDogWebBoot.generated.cs", generated);
        var boot = output.Assembly.GetTypeByMetadataName("TwoDogWebBoot");
        Assert.NotNull(boot);
        Assert.Equal(Accessibility.Public, boot!.DeclaredAccessibility);
        Assert.Single(boot.GetMembers("PluginsInitializer"));
        AssertNoErrors(output);
    }

    [Fact]
    public async Task ProjectTwoDogWebBootReplacesGeneratedOne()
    {
        const string source = """
            public static class TwoDogWebBoot
            {
                public static System.IntPtr PluginsInitializer() => System.IntPtr.Zero;
            }
            """;
        var (generated, output) = await RunAsync(allowUnsafe: true, source);

        Assert.DoesNotContain("TwoDogWebBoot.generated.cs", generated);
        Assert.Contains("GodotPlugins.Game.generated.cs", generated);
        AssertNoErrors(output);
    }

    [Fact]
    public async Task HandwrittenBootstrapStillCompiles()
    {
        // The bootstrap 2dog templates shipped before the generated accessor existed.
        const string source = """
            using System;
            using Godot.NativeInterop;

            namespace GodotPlugins.Game
            {
                internal static partial class Main
                {
                    internal static unsafe IntPtr TwoDogGetInitializePointer() =>
                        (IntPtr)(delegate* unmanaged<IntPtr, IntPtr, IntPtr, int, godot_bool>)&InitializeFromGameProject;
                }
            }

            public static class TwoDogWebBoot
            {
                public static IntPtr PluginsInitializer() => GodotPlugins.Game.Main.TwoDogGetInitializePointer();
            }
            """;
        var (generated, output) = await RunAsync(allowUnsafe: true, source);

        Assert.DoesNotContain("TwoDogWebBoot.generated.cs", generated);
        AssertNoErrors(output);
    }

    [Fact]
    public async Task SkipsTwoDogWebBootWithoutUnsafeCode()
    {
        var (generated, output) = await RunAsync(allowUnsafe: false);

        Assert.DoesNotContain("TwoDogWebBoot.generated.cs", generated);
        Assert.Contains("GodotPlugins.Game.generated.cs", generated);
        AssertNoErrors(output);
    }

    [Fact]
    public async Task InitializerResetsScriptBridgeOnRestart()
    {
        const string script = """
            [assembly: Godot.AssemblyHasScripts(new[] { typeof(RestartScript) })]
            [Godot.ScriptPath("res://Restart.cs")]
            public partial class RestartScript : Godot.GodotObject { }
            """;
        var (_, output) = await RunAsync(allowUnsafe: true, script);
        using var image = new MemoryStream();
        var emitted = output.Emit(image);
        Assert.True(emitted.Success, string.Join(System.Environment.NewLine, emitted.Diagnostics));
        image.Position = 0;

        var context = new AssemblyLoadContext("Godot restart test", isCollectible: true);
        try
        {
            var api = context.LoadFromAssemblyPath(Constants.GodotSharpAssembly.Location);
            var game = context.LoadFromStream(image);
            var initializer = (IntPtr)game.GetType("TwoDogWebBoot")!.GetMethod("PluginsInitializer")!.Invoke(null, null)!;
            ExerciseTwoEngineSessions(api, initializer);
        }
        finally
        {
            context.Unload();
        }
    }

    private static unsafe void ExerciseTwoEngineSessions(Assembly api, IntPtr entryPoint)
    {
        var native = api.GetType(typeof(NativeFuncs).FullName!)!.GetNestedType("UnmanagedCallbacks", BindingFlags.NonPublic)!;
        int size = Marshal.SizeOf(native);
        byte* table = stackalloc byte[size];
        new Span<byte>(table, size).Clear();
        *(delegate* unmanaged<godot_bool>*)(table + Marshal.OffsetOf(native, "godotsharp_dotnet_module_is_initialized")) = &IsInitialized;
        *(delegate* unmanaged<ulong*, ulong*, ulong*, ulong*, void>*)(table + Marshal.OffsetOf(native, "godotsharp_initialize_marshaling_information")) = &GetOffsets;

        var initialize = (delegate* unmanaged<IntPtr, IntPtr, IntPtr, int, godot_bool>)entryPoint;
        var attach = api.GetType(typeof(ScriptManagerBridge).FullName!)!
            .GetMethod("AddScriptBridgeCore", BindingFlags.NonPublic | BindingFlags.Static)!
            .CreateDelegate<Func<IntPtr, string, bool>>();
        ManagedCallbacks callbacks;
        for (int session = 1; session <= 2; session++)
        {
            Assert.Equal(godot_bool.True, initialize(0, (IntPtr)(&callbacks), (IntPtr)table, size));
            Assert.Equal(godot_bool.False, callbacks.ScriptManagerBridge_ScriptIsOrInherits(1, 1));
            Assert.True(attach(session, "res://Restart.cs"));
            Assert.Equal(godot_bool.True, callbacks.ScriptManagerBridge_ScriptIsOrInherits(session, session));
        }
    }

    [UnmanagedCallersOnly]
    private static godot_bool IsInitialized() => godot_bool.False;

    [UnmanagedCallersOnly]
    private static unsafe void GetOffsets(ulong* refCount, ulong* capacity, ulong* size, ulong* data)
    {
        *refCount = 0;
        *capacity = 8;
        *size = 16;
        *data = 24;
    }
}
