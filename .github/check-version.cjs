// Stops a release build when the tag (v0.1.0) doesn't match the version in package.json, tauri.conf.json and Cargo.toml.
// Used by .github/workflows/build.yml: node .github/check-version.cjs v0.1.0
const fs = require("node:fs");
const path = require("node:path");

const read = (file) => fs.readFileSync(path.join(__dirname, "..", file), "utf8");
const tag = process.argv[2] ?? "";
const versions = {
  "package.json": JSON.parse(read("package.json")).version,
  "src-tauri/tauri.conf.json": JSON.parse(read("src-tauri/tauri.conf.json")).version,
  "src-tauri/Cargo.toml": /^version\s*=\s*"([^"]+)"/m.exec(read("src-tauri/Cargo.toml"))?.[1],
};

const wrong = Object.entries(versions).filter(([, version]) => `v${version}` !== tag);
for (const [file, version] of wrong) console.error(`${file} says ${version}, but the tag is ${tag || "missing"}`);
if (wrong.length) process.exit(1);
console.log(`${tag} matches all three files`);
