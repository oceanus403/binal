"use strict";

const assert = require("node:assert");
const { test } = require("node:test");
const { parseError } = require("./diagnostics");

test("an error has its message and range", () => {
  const output = [
    "-: error: in type `S`: unknown name `z`",
    "  --> 3:3",
    "   |",
    "   |   y: [u8; z] }",
    "   |   ^^^^^^^^^^",
    "",
  ].join("\n");
  assert.deepStrictEqual(parseError(output), {
    message: "in type `S`: unknown name `z`",
    line: 2,
    start: 2,
    end: 12,
  });
});

test("output without a position has no error to place", () => {
  assert.strictEqual(parseError("cannot read -"), undefined);
});
