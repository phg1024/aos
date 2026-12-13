//go:build !unix

package cmdgroup

func killGroup(int) error { return ErrUnsupported }
