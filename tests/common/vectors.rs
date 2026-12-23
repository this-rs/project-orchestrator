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

/// A question, and what is around it.
pub struct Around {
    pub question: Vec<f32>,
    aside: Vec<f32>,
}

impl Around {
    pub fn new() -> Self {
        let seed = || uuid::Uuid::new_v4().as_u128() as u64;
        let ((question, _), (_, aside)) = (
            random_orthonormal_pair(seed()),
            random_orthonormal_pair(seed()),
        );
        let aside = orthogonalise(&aside, &question);
        Self { question, aside }
    }

    /// The vector at this cosine from the question.
    pub fn at(&self, cos: f32) -> Vec<f32> {
        mix(&self.question, &self.aside, cos)
    }
}

/// The score of a vector at this cosine from the question, the least number that they all are far from.
pub fn close(score: f64, cos: f64) -> bool {
    // Neo4j computes in single precision.
    (score - (1.0 + cos) / 2.0).abs() < 1e-2
}
