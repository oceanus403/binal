"use strict";

/**
 * The error `binal check` printed, with the zero-based range it points
 * at, or `undefined` if it printed none.
 *
 * @param {string} output
 */
function parseError(output) {
  const found = /error: ([^]*?)\r?\n\s*--> (\d+):(\d+)/.exec(output);
  if (!found) return undefined;
  const carets = /^\s*\|\s*(\^+)\s*$/m.exec(output);
  const start = Number(found[3]) - 1;
  return {
    message: found[1],
    line: Number(found[2]) - 1,
    start,
    end: start + (carets ? carets[1].length : 1),
  };
}

module.exports = { parseError };
