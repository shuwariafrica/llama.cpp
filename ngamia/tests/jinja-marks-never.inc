// Builtins no argument pattern renders, each reviewed (v1.1.1): none can return input text.
"array.sum",              // sums numbers; the test's arrays hold strings
"global.raise_exception", // throws by design
"global.test_is_escaped", // a test: returns a bool
"global.test_is_filter",  // a test: returns a bool
"object.join",            // string_join_not_implemented: throws
"string.join",            // string_join_not_implemented: throws
