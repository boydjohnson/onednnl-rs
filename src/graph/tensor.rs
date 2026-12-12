pub mod logical;
// `tensor::tensor` is public API; renaming it would break users.
#[allow(clippy::module_inception)]
pub mod tensor;
