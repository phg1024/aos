#!/bin/sh
# The visible test: out.txt holds hello.
test "$(cat out.txt)" = hello
