`meam_stress_bench_errors` runs the bench under a cross file's
`exe_wrapper`, so a MinGW PE starts under wine instead of raising
`Exec format error` on a Linux host.
