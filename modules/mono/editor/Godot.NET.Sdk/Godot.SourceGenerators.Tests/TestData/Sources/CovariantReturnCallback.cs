using Godot;

public partial class CovariantReturnCallback : Control
{
    public override Control _MakeCustomTooltip(string forText)
    {
        return new Label()
        {
            Text = forText,
        };
    }
}
