package main

import (
	"fmt"
	"go/ast"
	"go/format"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// Mechanical is the chapter's non-agent baseline: the rewrite a script
// would make, site by site, with no reading of what a site means.
//
//	CallTimeout(ctx, c, m, req, X)    → Call(ctx, c, m, req, Options{Timeout: time.Duration(X) * time.Second})
//	CallRetry(ctx, c, m, req, X, N)   → Call(ctx, c, m, req, Options{Timeout: time.Duration(X) * time.Second, Retries: N - 1})
//
// It gets every literal site right and every site whose value can be zero
// wrong. It rewrites in place the Go files of tree in the allowed paths and
// returns how many sites it rewrote.
func Mechanical(tree string, allowed []string, rpcPath string) (int, error) {
	files, err := listFiles(tree)
	if err != nil {
		return 0, err
	}
	total := 0
	for _, rel := range files {
		if !strings.HasSuffix(rel, ".go") || !underAny(rel, allowed) {
			continue
		}
		file := filepath.Join(tree, filepath.FromSlash(rel))
		src, err := os.ReadFile(file)
		if err != nil {
			return total, err
		}
		out, n, err := rewriteFile(src, rpcPath)
		if err != nil {
			return total, fmt.Errorf("%s: %w", rel, err)
		}
		if n == 0 {
			continue
		}
		if err := os.WriteFile(file, out, 0o644); err != nil {
			return total, err
		}
		total += n
	}
	return total, nil
}

type edit struct {
	start, end int
	text       string
}

func rewriteFile(src []byte, rpcPath string) ([]byte, int, error) {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "", src, parser.ParseComments|parser.SkipObjectResolution)
	if err != nil {
		return nil, 0, err
	}
	name := ""
	for _, spec := range file.Imports {
		if p, _ := strconv.Unquote(spec.Path.Value); p == rpcPath {
			name = pathBase(rpcPath)
			if spec.Name != nil {
				name = spec.Name.Name
			}
		}
	}
	if name == "" || name == "." || name == "_" {
		return src, 0, nil
	}
	text := func(n ast.Node) string {
		return string(src[fset.Position(n.Pos()).Offset:fset.Position(n.End()).Offset])
	}
	var edits []edit
	ast.Inspect(file, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		sel, ok := call.Fun.(*ast.SelectorExpr)
		if !ok {
			return true
		}
		if x, ok := sel.X.(*ast.Ident); !ok || x.Name != name {
			return true
		}
		var args []string
		for _, a := range call.Args {
			args = append(args, text(a))
		}
		var options string
		switch {
		case sel.Sel.Name == "CallTimeout" && len(args) == 5:
			options = fmt.Sprintf("%s.Options{Timeout: time.Duration(%s) * time.Second}", name, args[4])
		case sel.Sel.Name == "CallRetry" && len(args) == 6:
			options = fmt.Sprintf("%s.Options{Timeout: time.Duration(%s) * time.Second, Retries: %s - 1}", name, args[4], args[5])
		default:
			return true
		}
		replacement := fmt.Sprintf("%s.Call(%s, %s)", name, strings.Join(args[:4], ", "), options)
		edits = append(edits, edit{fset.Position(call.Pos()).Offset, fset.Position(call.End()).Offset, replacement})
		return false
	})
	if len(edits) == 0 {
		return src, 0, nil
	}
	sort.Slice(edits, func(i, j int) bool { return edits[i].start > edits[j].start })
	out := append([]byte{}, src...)
	for _, e := range edits {
		out = append(out[:e.start], append([]byte(e.text), out[e.end:]...)...)
	}
	out, err = addImport(out, "time")
	if err != nil {
		return nil, 0, err
	}
	formatted, err := format.Source(out)
	if err != nil {
		return nil, 0, err
	}
	return formatted, len(edits), nil
}

// addImport adds an import of path to a file that lacks one, at the top
// of its first parenthesized import block, or as a new block.
func addImport(src []byte, path string) ([]byte, error) {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "", src, parser.ImportsOnly)
	if err != nil {
		return nil, err
	}
	for _, spec := range file.Imports {
		if p, _ := strconv.Unquote(spec.Path.Value); p == path {
			return src, nil
		}
	}
	line := strconv.Quote(path)
	for _, decl := range file.Decls {
		gen, ok := decl.(*ast.GenDecl)
		if !ok || gen.Tok != token.IMPORT {
			continue
		}
		if gen.Lparen.IsValid() {
			at := fset.Position(gen.Lparen).Offset + 1
			return append(src[:at:at], append([]byte("\n\t"+line), src[at:]...)...), nil
		}
		at := fset.Position(gen.End()).Offset
		return append(src[:at:at], append([]byte("\nimport "+line), src[at:]...)...), nil
	}
	at := fset.Position(file.Name.End()).Offset
	return append(src[:at:at], append([]byte("\n\nimport "+line), src[at:]...)...), nil
}
