package main

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// Deprecated are the functions the migration removes.
var Deprecated = []string{"CallTimeout", "CallRetry"}

// Hit is one reference to a deprecated function.
type Hit struct {
	File string `json:"file"`
	Line int    `json:"line"`
	What string `json:"what"`
}

func isDeprecated(name string) bool {
	for _, d := range Deprecated {
		if name == d {
			return true
		}
	}
	return false
}

// searchFile finds the references in one Go source to the deprecated
// functions of the package at rpcPath, under whatever name it is imported:
// selector expressions on the import's name (calls and method values
// alike), and, where it is dot-imported, any use of the bare names. A file
// that does not parse is a hit: nothing about it can be shown.
func searchFile(rel string, src []byte, rpcPath string) []Hit {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, rel, src, parser.SkipObjectResolution)
	if err != nil {
		return []Hit{{File: rel, Line: 0, What: "does not parse"}}
	}
	names := map[string]bool{}
	dot := false
	for _, spec := range file.Imports {
		path, err := strconv.Unquote(spec.Path.Value)
		if err != nil || path != rpcPath {
			continue
		}
		switch {
		case spec.Name == nil:
			names[pathBase(rpcPath)] = true
		case spec.Name.Name == ".":
			dot = true
		case spec.Name.Name != "_":
			names[spec.Name.Name] = true
		}
	}
	if len(names) == 0 && !dot {
		return nil
	}
	var hits []Hit
	selectors := map[*ast.Ident]bool{}
	ast.Inspect(file, func(n ast.Node) bool {
		sel, ok := n.(*ast.SelectorExpr)
		if !ok {
			return true
		}
		selectors[sel.Sel] = true
		if x, ok := sel.X.(*ast.Ident); ok && names[x.Name] && isDeprecated(sel.Sel.Name) {
			hits = append(hits, Hit{File: rel, Line: fset.Position(sel.Pos()).Line, What: x.Name + "." + sel.Sel.Name})
		}
		return true
	})
	if dot {
		declared := map[*ast.Ident]bool{}
		for _, decl := range file.Decls {
			if fn, ok := decl.(*ast.FuncDecl); ok {
				declared[fn.Name] = true
			}
		}
		ast.Inspect(file, func(n ast.Node) bool {
			id, ok := n.(*ast.Ident)
			if ok && isDeprecated(id.Name) && !selectors[id] && !declared[id] {
				hits = append(hits, Hit{File: rel, Line: fset.Position(id.Pos()).Line, What: ". " + id.Name})
			}
			return true
		})
	}
	return hits
}

func pathBase(importPath string) string {
	if i := strings.LastIndex(importPath, "/"); i >= 0 {
		return importPath[i+1:]
	}
	return importPath
}

// search runs searchFile over every Go file of tree in the allowed paths.
func search(tree string, allowed []string, rpcPath string) ([]Hit, error) {
	files, err := listFiles(tree)
	if err != nil {
		return nil, err
	}
	hits := []Hit{}
	for _, rel := range files {
		if !strings.HasSuffix(rel, ".go") || !underAny(rel, allowed) {
			continue
		}
		src, err := os.ReadFile(filepath.Join(tree, filepath.FromSlash(rel)))
		if err != nil {
			return nil, fmt.Errorf("%s: %w", rel, err)
		}
		hits = append(hits, searchFile(rel, src, rpcPath)...)
	}
	sort.SliceStable(hits, func(i, j int) bool {
		if hits[i].File != hits[j].File {
			return hits[i].File < hits[j].File
		}
		return hits[i].Line < hits[j].Line
	})
	return hits, nil
}
