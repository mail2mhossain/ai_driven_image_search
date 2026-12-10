; Smriti's additions to the installer Tauri makes.
;
; The uninstaller's own page has the box "Delete the application data". Ticked, it removes
; the indexes, the downloaded models, the settings and the log (all of them live in
; %LOCALAPPDATA%\com.korpustech.smriti). Left clear, they stay for a later install.
; The API keys are not in that folder: they are in the Windows Credential Manager, so the
; same box removes them here. An update never removes anything.
!macro NSIS_HOOK_POSTUNINSTALL
  ${If} $DeleteAppDataCheckboxState = 1
  ${AndIf} $UpdateMode <> 1
    nsExec::Exec 'cmdkey /delete:anthropic-api-key.Smriti'
    Pop $0
    nsExec::Exec 'cmdkey /delete:gemini-api-key.Smriti'
    Pop $0
    nsExec::Exec 'cmdkey /delete:openai-api-key.Smriti'
    Pop $0
  ${EndIf}
!macroend
