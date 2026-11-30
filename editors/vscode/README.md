# binal for Visual Studio Code

Syntax highlighting for `.binal` schemas, and their errors as you type.

Errors come from the `binal` command. Install it with
`cargo install --git https://github.com/oceanus403/binal binal-cli`, or set
`binal.path` to where it is. Highlighting works without it.

To install the extension from a checkout, package it and install the
package:

```bash
cd editors/vscode
npx @vscode/vsce package --skip-license
code --install-extension binal-0.1.0.vsix
```

Any other editor that reads TextMate grammars can use
`syntaxes/binal.tmLanguage.json`.
