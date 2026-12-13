//go:build !linux && !darwin

package cmdgroup

func identity(int) (Proc, error) { return Proc{}, ErrUnsupported }

// Table is unavailable here.
func Table() (map[int]Proc, error) { return nil, ErrUnsupported }
