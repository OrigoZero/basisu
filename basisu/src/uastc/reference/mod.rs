//! The UASTC transcoder as basisu 0.1.0 shipped it, with its byte-wise bit
//! readers and writers: the reference `unpack`, `bc7` and `astc_pack` are
//! held to byte for byte, by the tests below and by a dependent's own tests
//! through the `reference` feature.

#![allow(dead_code)]

pub mod astc_pack;
pub mod bc7;
pub mod unpack;

#[cfg(test)]
mod tests;
