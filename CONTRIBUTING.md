# Contributing

Use the documented public interfaces and preserve generated token IDs and independent
sequence boundaries. Changes to reward allocation, weights or scheduling must state
the objective they implement and include behavior/gradient regression tests.

Keep framework-specific adapters in examples, and explain their changes against
the generic integration contract. The core must remain independent of trainer imports;
new framework examples do not require another installable distribution.

Run the local demo and CPU tests first. Slime contract tests require the pinned,
patched separate checkout. GPU integration changes need an explicit sampling →
update → synchronization validation record. Do not add service credentials, private
absolute paths or generated experiment artifacts. See docs/release_scope.md for scope.
