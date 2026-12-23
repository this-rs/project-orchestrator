//! Vectors at a known distance of one another, in a direction of their own: a store shared by several
//! tests holds no other near them.

/// How many numbers a vector has: what the vector indexes of Neo4j are made for.
pub const DIM: usize = 768;

/// Two unit vectors of a pseudo-random dense direction (xorshift, seeded):
/// one for the query, one to build the other cosines from.
pub fn random_orthonormal_pair(seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut state = seed | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0
    };
    let q = normalise((0..DIM).map(|_| next()).collect());
    let r: Vec<f32> = (0..DIM).map(|_| next()).collect();
    (q.clone(), orthogonalise(&r, &q))
}

fn normalise(v: Vec<f32>) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.into_iter().map(|x| x / norm).collect()
}

/// The unit vector of `v` minus its projection on the unit vector `q`.
pub fn orthogonalise(v: &[f32], q: &[f32]) -> Vec<f32> {
    let dot: f32 = v.iter().zip(q).map(|(a, b)| a * b).sum();
    normalise(v.iter().zip(q).map(|(a, b)| a - dot * b).collect())
}

/// The unit vector at cosine `cos` from `q`, in the plane of `q` and `u`
/// (`q` and `u` orthonormal).
pub fn mix(q: &[f32], u: &[f32], cos: f32) -> Vec<f32> {
    let sin = (1.0 - cos * cos).sqrt();
    q.iter().zip(u).map(|(a, b)| cos * a + sin * b).collect()
}
