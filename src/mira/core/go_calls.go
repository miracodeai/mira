// Type-check a bounded, committed Go source snapshot without loading external code.
package main

import (
	"encoding/json"
	"fmt"
	"go/ast"
	"go/build"
	"go/parser"
	"go/token"
	"go/types"
	"io"
	"os"
	"path"
	"runtime"
	"sort"
	"strings"
)

type input struct {
	Before, Head           map[string]string
	Changed                map[string][]int
	BaseModule, HeadModule string
	GOOS, GOARCH           string
}

type call struct {
	Key, Caller, Callee, Signature, Problem string
	Line, Anchor                            int
	Clean                                   bool
}

type analysis struct {
	files    *token.FileSet
	sources  map[string]string
	module   string
	packages map[string]*types.Package
	active   map[string]bool
	parsed   map[string][]*ast.File
	changed  map[string][]int
	calls    []call
}

func (a *analysis) Import(name string) (*types.Package, error) {
	if name != a.module && !strings.HasPrefix(name, a.module+"/") {
		return nil, fmt.Errorf("unavailable import: %s", name)
	}
	if a.active[name] {
		return nil, fmt.Errorf("cyclic import: %s", name)
	}
	if pkg := a.packages[name]; pkg != nil {
		return pkg, nil
	}
	dir := strings.TrimPrefix(strings.TrimPrefix(name, a.module), "/")
	if dir == "" {
		dir = "."
	}
	return a.check(name, a.parsed[dir], false)
}

func (a *analysis) check(name string, files []*ast.File, withTests bool) (*types.Package, error) {
	if len(files) == 0 {
		return nil, fmt.Errorf("missing package: %s", name)
	}
	a.active[name] = true
	defer delete(a.active, name)
	objects := &types.Info{Uses: map[*ast.Ident]types.Object{}}
	var errors []types.Error
	config := types.Config{Importer: a, Error: func(err error) {
		if e, ok := err.(types.Error); ok {
			errors = append(errors, e)
		}
	}}
	pkg, err := config.Check(name, a.files, files, objects)
	if pkg != nil && !withTests {
		a.packages[name] = pkg
	}
	for _, file := range files {
		if withTests && !a.isTest(file) {
			continue
		}
		ordinals := map[string]int{}
		ast.Inspect(file, func(node ast.Node) bool {
			expr, ok := node.(*ast.CallExpr)
			if !ok {
				return true
			}
			var id *ast.Ident
			switch fn := expr.Fun.(type) {
			case *ast.Ident:
				id = fn
			case *ast.SelectorExpr:
				id = fn.Sel
			}
			target, ok := objects.Uses[id].(*types.Func)
			if !ok || target.Pkg() == nil {
				return true
			}
			sig := target.Signature()
			caller, decl := a.files.PositionFor(expr.Pos(), false), a.files.PositionFor(target.Pos(), false)
			lines := a.changed[decl.Filename]
			if len(lines) == 0 || caller.Filename == decl.Filename {
				return true
			}
			anchor := 0
			for _, line := range lines {
				if line == decl.Line {
					anchor = line
					break
				}
			}
			content := a.sources[caller.Filename]
			end := a.files.PositionFor(expr.End(), false).Offset
			if caller.Offset < 0 || end > len(content) || caller.Offset >= end {
				return true
			}
			identity := strings.Join([]string{caller.Filename, decl.Filename, target.FullName(), content[caller.Offset:end]}, "\x00")
			ordinal := ordinals[identity]
			ordinals[identity]++
			row := call{
				Key: fmt.Sprintf("%s\x00%d", identity, ordinal), Caller: caller.Filename, Callee: decl.Filename,
				Signature: fmt.Sprintf("%d:%t", sig.Params().Len(), sig.Variadic()), Line: caller.Line,
				Anchor: anchor, Clean: true,
			}
			for _, e := range errors {
				if e.Pos < expr.Pos() || e.Pos > expr.End() {
					continue
				}
				row.Clean = false
				nested := false
				ast.Inspect(expr, func(node ast.Node) bool {
					child, ok := node.(*ast.CallExpr)
					if ok && child != expr && child.Pos() <= e.Pos && e.Pos < child.End() {
						nested = true
						return false
					}
					return !nested
				})
				if nested {
					continue
				}
				for _, message := range []string{"not enough arguments in call", "too many arguments in call"} {
					if strings.HasPrefix(e.Msg, message) {
						row.Problem = message
					}
				}
			}
			a.calls = append(a.calls, row)
			return true
		})
	}
	return pkg, err
}

func (a *analysis) isTest(file *ast.File) bool {
	return strings.HasSuffix(a.files.PositionFor(file.Pos(), false).Filename, "_test.go")
}

func inspect(sources map[string]string, module, goos, goarch string, changed map[string][]int) []call {
	a := analysis{
		files: token.NewFileSet(), sources: sources, module: module, changed: changed,
		packages: map[string]*types.Package{}, active: map[string]bool{}, parsed: map[string][]*ast.File{},
	}
	ctx := build.Default
	ctx.GOOS, ctx.GOARCH, ctx.CgoEnabled = goos, goarch, false
	ctx.OpenFile = func(name string) (io.ReadCloser, error) {
		source, ok := sources[name]
		if !ok {
			return nil, os.ErrNotExist
		}
		return io.NopCloser(strings.NewReader(source)), nil
	}
	names := make([]string, 0, len(sources))
	for name := range sources {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		match, err := ctx.MatchFile(path.Dir(name), path.Base(name))
		if err != nil || !match {
			continue
		}
		f, err := parser.ParseFile(a.files, name, sources[name], 0)
		if err == nil {
			a.parsed[path.Dir(name)] = append(a.parsed[path.Dir(name)], f)
		}
	}
	dirs := make([]string, 0, len(a.parsed))
	for dir := range a.parsed {
		dirs = append(dirs, dir)
	}
	sort.Strings(dirs)
	tests := map[string][]*ast.File{}
	for _, dir := range dirs {
		files := a.parsed[dir]
		var packageName string
		for _, file := range files {
			if !a.isTest(file) {
				packageName = file.Name.Name
				break
			}
		}
		if packageName == "" {
			delete(a.parsed, dir)
			continue
		}
		// Keep test-only declarations out of the package imported by other files.
		ordinary := make([]*ast.File, 0, len(files))
		for _, file := range files {
			if file.Name.Name == packageName {
				if a.isTest(file) {
					tests[dir] = append(tests[dir], file)
				} else {
					ordinary = append(ordinary, file)
				}
			}
		}
		a.parsed[dir] = ordinary
	}
	for _, dir := range dirs {
		if len(a.parsed[dir]) == 0 {
			continue
		}
		name := module
		if dir != "." {
			name += "/" + dir
		}
		_, _ = a.Import(name)
		if len(tests[dir]) > 0 {
			_, _ = a.check(name, append(a.parsed[dir], tests[dir]...), true)
		}
	}
	return a.calls
}

func main() {
	var in input
	if err := json.NewDecoder(os.Stdin).Decode(&in); err != nil {
		panic(err)
	}
	if in.GOOS == "" {
		in.GOOS = runtime.GOOS
	}
	if in.GOARCH == "" {
		in.GOARCH = runtime.GOARCH
	}
	old := map[string]call{}
	for _, row := range inspect(in.Before, in.BaseModule, in.GOOS, in.GOARCH, in.Changed) {
		old[row.Key] = row
	}
	seen := map[string]bool{}
	out := []call{}
	for _, row := range inspect(in.Head, in.HeadModule, in.GOOS, in.GOARCH, in.Changed) {
		base := old[row.Key]
		anchor := fmt.Sprintf("%s:%d", row.Callee, row.Anchor)
		if row.Anchor == 0 || row.Problem == "" || !base.Clean || base.Signature == row.Signature || seen[anchor] {
			continue
		}
		seen[anchor] = true
		out = append(out, row)
	}
	if err := json.NewEncoder(os.Stdout).Encode(out); err != nil {
		panic(err)
	}
}
