Option Explicit

Dim shell, fso, runner, quote, command
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
runner = fso.BuildPath(fso.GetParentFolderName(WScript.ScriptFullName), "run_paper_update.cmd")
quote = Chr(34)
command = quote & shell.ExpandEnvironmentStrings("%ComSpec%") & quote & _
    " /d /s /c " & quote & quote & runner & quote & quote
WScript.Quit shell.Run(command, 0, True)
