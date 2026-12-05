package tools

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"syscall"
	"unicode/utf8"
)

// MaxSourceBytes caps a file published by path. Past it the store and every later
// read carry more than the agent can page through, so the refusal says so.
const MaxSourceBytes = 1 << 20

// ErrBadSource is a file a publish cannot take: not a regular file, not UTF-8,
// or over MaxSourceBytes.
var ErrBadSource = errors.New("publish_artifact cannot take this file")

// ReadSource returns the bytes of the file req's path names, for a publish that
// takes them from there instead of from what the model typed. It reaches only what
// read_file would, under the same check. A body is text, so a file that is not
// UTF-8 is refused: storing it would change its bytes.
func (r *Runtime) ReadSource(ctx context.Context, req Request) ([]byte, error) {
	if r.RecordedSource != nil {
		return r.RecordedSource(ctx, req)
	}
	path, err := requiredPath(req)
	if err != nil {
		return nil, err
	}
	if err := r.readDenied(path, req); err != nil {
		return nil, err
	}
	// Non-blocking, so that a FIFO is refused below and not waited on.
	file, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NONBLOCK, 0)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("%w: %s is not a regular file", ErrBadSource, path)
	}
	content, err := io.ReadAll(io.LimitReader(file, MaxSourceBytes+1))
	if err != nil {
		return nil, err
	}
	if len(content) > MaxSourceBytes {
		return nil, fmt.Errorf("%w: %s is over %d bytes", ErrBadSource, path, MaxSourceBytes)
	}
	if !utf8.Valid(content) {
		return nil, fmt.Errorf("%w: %s is not UTF-8 text", ErrBadSource, path)
	}
	return content, nil
}

// SourceDigest is what a publish by reference records of a file in place of its
// bytes: the path as named, its size and its sha256.
type SourceDigest struct {
	Path   string
	Size   int64
	SHA256 string
}

// DigestSource hashes the file at path for a publish by reference, or for a read
// that checks one. It reaches only what read_file would, under the same check, and
// takes any regular file of any size: the bytes are streamed through the hash and
// never held whole, and the store keeps none of them.
func (r *Runtime) DigestSource(ctx context.Context, req Request, path string) (SourceDigest, error) {
	if path == "" {
		return SourceDigest{}, fmt.Errorf("%s requires a path", req.Tool)
	}
	path = filepath.Clean(path)
	if err := r.readDenied(path, req); err != nil {
		return SourceDigest{}, err
	}
	// Non-blocking, so that a FIFO is refused below and not waited on.
	file, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NONBLOCK, 0)
	if err != nil {
		return SourceDigest{}, err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return SourceDigest{}, err
	}
	if !info.Mode().IsRegular() {
		return SourceDigest{}, fmt.Errorf("%w: %s is not a regular file", ErrBadSource, path)
	}
	hash := sha256.New()
	size, err := io.Copy(hash, contextReader{ctx: ctx, reader: file})
	if err != nil {
		return SourceDigest{}, err
	}
	return SourceDigest{Path: path, Size: size, SHA256: hex.EncodeToString(hash.Sum(nil))}, nil
}

// contextReader stops a long read once its context is done, so a cancelled call
// does not hash a large file to its end.
type contextReader struct {
	ctx    context.Context
	reader io.Reader
}

func (c contextReader) Read(p []byte) (int, error) {
	if err := c.ctx.Err(); err != nil {
		return 0, fmt.Errorf("%w: %w", ErrToolCancelled, err)
	}
	return c.reader.Read(p)
}
