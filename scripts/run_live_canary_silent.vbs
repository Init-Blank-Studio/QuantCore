Option Explicit

Dim shell, fso, repo, python, quote, command, index, token, config
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
repo = fso.GetParentFolderName(fso.GetParentFolderName(WScript.ScriptFullName))
python = fso.BuildPath(repo, ".venv\Scripts\pythonw.exe")
quote = Chr(34)
command = quote & python & quote & " -B -m quantcore.ops.live_job --no-live"

index = 0
Do While index < WScript.Arguments.Count
    token = WScript.Arguments(index)
    Select Case token
        Case "--live", "--no-live", "--i-confirm-live-orders", "--notify", "--no-notify"
            command = command & " " & token
        Case "--config"
            index = index + 1
            If index >= WScript.Arguments.Count Then WScript.Quit 2
            config = WScript.Arguments(index)
            Select Case config
                Case "configs/live_canary_tsmom.yaml", "configs/live_canary_s2d.yaml"
                    command = command & " --config " & quote & config & quote
                Case Else
                    WScript.Quit 2
            End Select
        Case Else
            WScript.Quit 2
    End Select
    index = index + 1
Loop

If Not fso.FileExists(python) Then WScript.Quit 1
shell.CurrentDirectory = repo
WScript.Quit shell.Run(command, 0, True)
