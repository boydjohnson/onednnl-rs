/// Bindings to the graph api of oneDNN
pub mod compiled_partition;
// `graph::graph` is public API; renaming it would break users.
#[allow(clippy::module_inception)]
pub mod graph;
pub mod op;
pub mod ops_builders;
pub mod partition;
pub mod spec;
pub mod tensor;
