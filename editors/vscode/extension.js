"use strict";

const { execFile } = require("node:child_process");
const vscode = require("vscode");
const { parseError } = require("./diagnostics");

const DELAY_MS = 300;

/** @param {vscode.ExtensionContext} context */
function activate(context) {
  const diagnostics = vscode.languages.createDiagnosticCollection("binal");
  const timers = new Map();
  let warned = false;

  function check(document) {
    const command = vscode.workspace.getConfiguration("binal").get("path");
    const version = document.version;
    const child = execFile(command, ["check", "-"], (error, _out, err) => {
      if (document.isClosed || document.version !== version) return;
      // A string code: the command did not run at all.
      if (error && typeof error.code === "string") {
        diagnostics.delete(document.uri);
        if (!warned) {
          warned = true;
          vscode.window.showWarningMessage(
            `Cannot run ${command} (${error.code}). Set binal.path to the binal command to see schema errors.`,
          );
        }
        return;
      }
      if (!error) {
        diagnostics.delete(document.uri);
        return;
      }
      const found = parseError(err);
      const range = found
        ? new vscode.Range(found.line, found.start, found.line, found.end)
        : new vscode.Range(0, 0, 0, 1);
      diagnostics.set(document.uri, [
        new vscode.Diagnostic(range, found ? found.message : err.trim()),
      ]);
    });
    // The command may exit before it has read all of its input.
    child.stdin.on("error", () => {});
    child.stdin.end(document.getText());
  }

  function schedule(document) {
    if (document.languageId !== "binal" || !vscode.workspace.isTrusted) return;
    const key = document.uri.toString();
    clearTimeout(timers.get(key));
    timers.set(
      key,
      setTimeout(() => {
        timers.delete(key);
        if (!document.isClosed) check(document);
      }, DELAY_MS),
    );
  }

  context.subscriptions.push(
    diagnostics,
    vscode.workspace.onDidOpenTextDocument(schedule),
    vscode.workspace.onDidChangeTextDocument((e) => schedule(e.document)),
    vscode.workspace.onDidCloseTextDocument((d) => diagnostics.delete(d.uri)),
    vscode.workspace.onDidGrantWorkspaceTrust(() =>
      vscode.workspace.textDocuments.forEach(schedule),
    ),
  );
  vscode.workspace.textDocuments.forEach(schedule);
}

module.exports = { activate };
