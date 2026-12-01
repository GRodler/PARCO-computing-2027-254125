#!/bin/sh
# Run every tests/*.txt through the triangle counter and compare the
# result with the "# expected: N" line at the top of the file.
# Usage: tests/run_tests.sh [path/to/triangles]   (default: ./triangles)

BIN=${1:-./triangles}
DIR=$(dirname "$0")
pass=0
fail=0

if [ ! -x "$BIN" ]; then
    echo "error: $BIN not found or not executable (run make first)"
    exit 1
fi

for file in "$DIR"/*.txt; do
    name=$(basename "$file")
    expected=$(sed -n 's/^# expected: *\([0-9][0-9]*\).*/\1/p' "$file")
    # run first and save the exit status (in a pipe it would be lost),
    # then take the number after "triangles:" from the output
    out=$("$BIN" "$file")
    status=$?
    got=$(printf '%s\n' "$out" | sed -n 's/^triangles: *//p')

    if [ -z "$expected" ]; then
        echo "SKIP  $name (no '# expected:' line)"
    elif [ "$status" -eq 0 ] && [ "$got" = "$expected" ]; then
        echo "PASS  $name (triangles = $got)"
        pass=$((pass + 1))
    else
        echo "FAIL  $name (expected $expected, got '${got:-nothing}', exit $status)"
        fail=$((fail + 1))
    fi
done

echo "----"
echo "$pass passed, $fail failed"
[ "$fail" -eq 0 ]
