// Check newly incompatible calls to changed, committed declarations.
"use strict";

const fs = require("node:fs");
const ts = require(process.argv[2]);
const root = "/snapshot/";
const { before, head, changed, configs } = JSON.parse(fs.readFileSync(0, "utf8"));

function inspect(sources, rawConfig) {
  const files = new Map(Object.entries(sources).map(([name, text]) => [root + name, text]));
  const config = rawConfig ? ts.parseConfigFileTextToJson("tsconfig.json", rawConfig) : { config: {} };
  if (config.error || config.config.extends) {
    return null;
  }
  const converted = ts.convertCompilerOptionsFromJson(config.config.compilerOptions || {}, root);
  if (converted.errors.length) return null;
  const options = {
    strict: true, target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.Node16,
    moduleResolution: ts.ModuleResolutionKind.Node16, ...converted.options,
    noEmit: true, types: [], plugins: [], incremental: false, composite: false,
    allowJs: false,
  };
  if (options.paths && Object.values(options.paths).flat().some((p) => p.startsWith("/") || p.includes(".."))) {
    return null;
  }
  const host = ts.createCompilerHost(options);
  const libDir = ts.getDirectoryPath(ts.getDefaultLibFilePath(options));
  const read = host.readFile;
  const isLib = (name) => name.startsWith(libDir + "/") && /^lib\..*\.d\.ts$/.test(ts.getBaseFileName(name));
  host.readFile = (name) => files.get(name) ?? (isLib(name) ? read(name) : undefined);
  host.fileExists = (name) => files.has(name) || (isLib(name) && host.readFile(name) !== undefined);
  const directories = new Set([libDir]);
  for (const file of files.keys()) {
    let dir = ts.getDirectoryPath(file);
    while (dir && !directories.has(dir)) {
      directories.add(dir);
      dir = ts.getDirectoryPath(dir);
    }
  }
  host.directoryExists = (name) => directories.has(name);
  host.getDirectories = () => [];
  host.realpath = (name) => name;
  host.getCurrentDirectory = () => root;
  const program = ts.createProgram([...files.keys()].filter((p) => /\.tsx?$/.test(p)), options, host);
  if (program.getOptionsDiagnostics().length) return null;
  const checker = program.getTypeChecker();
  const rows = [];
  for (const source of program.getSourceFiles()) {
    if (!files.has(source.fileName) || source.isDeclarationFile) continue;
    if (program.getSyntacticDiagnostics(source).length) continue;
    const diagnostics = program.getSemanticDiagnostics(source);
    const ordinals = new Map();
    function visit(node) {
      if (ts.isCallExpression(node) && (ts.isIdentifier(node.expression) || ts.isPropertyAccessExpression(node.expression))) {
        let symbol = checker.getSymbolAtLocation(node.expression);
        if (symbol?.flags & ts.SymbolFlags.Alias) symbol = checker.getAliasedSymbol(symbol);
        const declarations = symbol?.declarations;
        if (declarations?.length && declarations.every(ts.isFunctionDeclaration)) {
          const decl = declarations.find((d) => d.body) || declarations[0];
          const target = decl.getSourceFile();
          const callee = target.fileName.slice(root.length);
          const signature = declarations.map((d) =>
            d.parameters.map((p) => [Boolean(p.questionToken || p.initializer), Boolean(p.dotDotDotToken)])
          );
          const caller = source.fileName.slice(root.length);
          if (caller !== callee && Object.hasOwn(changed, callee)) {
            const line = source.getLineAndCharacterOfPosition(node.getStart(source)).line + 1;
            const identity = JSON.stringify([caller, callee, symbol.name, node.getText(source)]);
            const ordinal = ordinals.get(identity) || 0;
            ordinals.set(identity, ordinal + 1);
            const problem = diagnostics.find((d) => [2554, 2555, 2575].includes(d.code) &&
              d.start >= node.expression.getStart(source) && d.start < node.end &&
              !ts.findAncestor(ts.getTokenAtPosition(source, d.start), (candidate) =>
                candidate === node ? "quit" : ts.isCallExpression(candidate) && candidate !== node));
            const clean = !diagnostics.some((d) => d.start >= node.getStart(source) && d.start < node.end);
            const start = target.getLineAndCharacterOfPosition(decl.getStart(target)).line + 1;
            const end = target.getLineAndCharacterOfPosition(decl.body?.getStart(target) ?? decl.end).line + 1;
            const anchor = changed[callee].find((n) => n >= start && n <= end);
            rows.push({ key: JSON.stringify([identity, ordinal]), caller, callee, signature, line, anchor,
              clean, problem: problem && ts.flattenDiagnosticMessageText(problem.messageText, " ") });
          }
        }
      }
      ts.forEachChild(node, visit);
    }
    visit(source);
  }
  return rows;
}

const old = inspect(before, configs[0]);
const current = inspect(head, configs[1]);
if (old === null || current === null) process.exit(2);
const previous = new Map(old.map((row) => [row.key, row]));
const seen = new Set();
const findings = current.filter((row) => {
  const base = previous.get(row.key);
  const anchor = row.callee + ":" + row.anchor;
  if (!row.problem || !row.anchor || !base?.clean ||
      JSON.stringify(base.signature) === JSON.stringify(row.signature) || seen.has(anchor)) return false;
  seen.add(anchor);
  return true;
});
process.stdout.write(JSON.stringify(findings));
