//go:build linux

package cmdgroup

import (
	"fmt"
	"os"
	"strconv"
	"strings"
)

// bootID names this boot, so a start time in ticks since boot is never
// compared across boots.
func bootID() string {
	raw, err := os.ReadFile("/proc/sys/kernel/random/boot_id")
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(raw))
}

// stat reads pid's /proc/<pid>/stat: state, process group, session and start
// time. The command name, in parentheses, may hold spaces and parentheses
// itself, so the fields are counted from the last ')'.
func stat(pid int, boot string) (Proc, error) {
	raw, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/stat")
	if err != nil {
		return Proc{}, err
	}
	line := string(raw)
	end := strings.LastIndexByte(line, ')')
	if end < 0 {
		return Proc{}, fmt.Errorf("/proc/%d/stat does not parse", pid)
	}
	fields := strings.Fields(line[end+1:])
	// fields[0] is field 3 (state); pgrp is field 5, session 6, starttime 22.
	if len(fields) < 20 {
		return Proc{}, fmt.Errorf("/proc/%d/stat is short", pid)
	}
	pgid, err1 := strconv.Atoi(fields[2])
	session, err2 := strconv.Atoi(fields[3])
	start, err3 := strconv.ParseInt(fields[19], 10, 64)
	if err1 != nil || err2 != nil || err3 != nil {
		return Proc{}, fmt.Errorf("/proc/%d/stat does not parse", pid)
	}
	return Proc{PID: pid, PGID: pgid, Session: session, Boot: boot, StartTime: start, Zombie: fields[0] == "Z" || fields[0] == "X"}, nil
}

func identity(pid int) (Proc, error) { return stat(pid, bootID()) }

// Table is every process /proc shows now. A process that ends while it is
// read is left out.
func Table() (map[int]Proc, error) {
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return nil, err
	}
	boot := bootID()
	table := map[int]Proc{}
	for _, entry := range entries {
		pid, err := strconv.Atoi(entry.Name())
		if err != nil {
			continue
		}
		if p, err := stat(pid, boot); err == nil {
			table[pid] = p
		}
	}
	return table, nil
}
