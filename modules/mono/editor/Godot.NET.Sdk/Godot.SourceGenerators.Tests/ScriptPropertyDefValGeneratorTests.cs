using System.Threading.Tasks;
using Xunit;

namespace Godot.SourceGenerators.Tests;

public class ScriptPropertyDefValGeneratorTests
{
    [Fact]
    public async Task ExportedFields()
    {
        await CSharpSourceGeneratorVerifier<ScriptPropertyDefValGenerator>.VerifyNoCompilerDiagnostics(
            new string[] { "ExportedFields.cs", "MoreExportedFields.cs" },
            new string[] { "ExportedFields_ScriptPropertyDefVal.generated.cs" }
        );
    }

    [Fact]
    public async Task ExportedProperties()
    {
        await CSharpSourceGeneratorVerifier<ScriptPropertyDefValGenerator>.VerifyNoCompilerDiagnostics(
            "ExportedProperties.cs",
            "ExportedProperties_ScriptPropertyDefVal.generated.cs"
        );
    }

    [Fact]
    public async Task ExportedProperties2()
    {
        await CSharpSourceGeneratorVerifier<ScriptPropertyDefValGenerator>.VerifyNoCompilerDiagnostics(
            "ExportedProperties2.cs", "ExportedProperties2_ScriptPropertyDefVal.generated.cs");
    }

    [Fact]
    public async Task ExportedComplexStrings()
    {
        await CSharpSourceGeneratorVerifier<ScriptPropertyDefValGenerator>.VerifyNoCompilerDiagnostics(
            "ExportedComplexStrings.cs",
            "ExportedComplexStrings_ScriptPropertyDefVal.generated.cs"
        );
    }

    [Fact]
    public async Task Inheritance()
    {
        await CSharpSourceGeneratorVerifier<ScriptPropertyDefValGenerator>.VerifyNoCompilerDiagnostics(
            new string[] { "Inheritance.cs" },
            new string[] { "InheritanceBase_ScriptPropertyDefVal.generated.cs", "InheritanceChild_ScriptPropertyDefVal.generated.cs" }
        );
    }
}
