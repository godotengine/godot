using System;
using System.IO;
using System.Reflection;
using System.Runtime.Loader;
using System.Threading;
using System.Threading.Tasks;
using GodotPlugins;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Xunit;

namespace Godot.SourceGenerators.Tests;

public class PluginLoadContextTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ResolvesPluginDependencyWithOrWithoutDiskResolver(bool bundled)
    {
        var hostDependency = typeof(PluginLoadContextTests).Assembly;
        string dependencyName = hostDependency.GetName().Name!;
        var directory = Directory.CreateTempSubdirectory();
        try
        {
            string plugin = Path.Combine(directory.FullName, "GodotPlugins.dll");
            File.Copy(typeof(PluginLoadContext).Assembly.Location, plugin);
            var references = await Constants.Net100.ResolveAsync(LanguageNames.CSharp, CancellationToken.None);
            var localDependency = CSharpCompilation.Create(dependencyName,
                new[] { CSharpSyntaxTree.ParseText("[assembly: System.Reflection.AssemblyVersion(\"9.0.0.0\")]") },
                references, new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
            using (var file = File.Create(Path.Combine(directory.FullName, dependencyName + ".dll")))
            {
                var result = localDependency.Emit(file);
                Assert.True(result.Success, string.Join("\n", result.Diagnostics));
            }

            var loader = bundled
                ? new PluginLoadContext(plugin, Array.Empty<string>(), AssemblyLoadContext.Default, true, resolver: null)
                : new PluginLoadContext(plugin, Array.Empty<string>(), AssemblyLoadContext.Default, true);
            try
            {
                var loaded = loader.LoadFromAssemblyName(new AssemblyName(dependencyName));
                if (bundled)
                    Assert.Same(hostDependency, loaded);
                else
                {
                    Assert.Same(loader, AssemblyLoadContext.GetLoadContext(loaded));
                    Assert.Equal(new Version(9, 0, 0, 0), loaded.GetName().Version);
                }
            }
            finally
            {
                loader.Unload();
            }
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }
}
