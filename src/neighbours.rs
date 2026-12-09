use crate::{Error, Result};

pub(crate) fn validate_matrix(x: &[impl AsRef<[f64]>], input: &'static str) -> Result<usize> {
    let width = x.first().map_or(0, |row| row.as_ref().len());
    if width == 0 {
        return Err(Error::EmptyMatrix { input });
    }
    for (row, values) in x.iter().enumerate() {
        let values = values.as_ref();
        if values.len() != width {
            return Err(Error::RaggedMatrix {
                input,
                row,
                expected: width,
                actual: values.len(),
            });
        }
        if let Some(column) = values.iter().position(|value| !value.is_finite()) {
            return Err(Error::NonFiniteFeature { input, row, column });
        }
    }
    Ok(width)
}

/// Scratch storage reused across training and prediction queries.
pub(crate) struct Workspace {
    distances: Vec<(usize, f64)>,
    running: Vec<usize>,
}

impl Workspace {
    pub fn new(n_train: usize, nc: usize) -> Self {
        Self {
            distances: Vec::with_capacity(n_train),
            running: vec![0; nc],
        }
    }

    /// Exact Euclidean neighbours. Training queries exclude self by row index,
    /// preserving other observations at identical coordinates. The returned slice
    /// borrows scratch storage and is replaced by the next query.
    pub fn nearest(
        &mut self,
        point: &[f64],
        train: &[impl AsRef<[f64]>],
        exclude: Option<usize>,
        max_k: usize,
    ) -> Result<&[(usize, f64)]> {
        let distances = &mut self.distances;
        distances.clear();
        for (j, row) in train.iter().enumerate() {
            if Some(j) == exclude {
                continue;
            }
            // hypot avoids squaring overflow for large but representable distances.
            let distance = point
                .iter()
                .zip(row.as_ref())
                .fold(0.0_f64, |d, (a, b)| d.hypot(a - b));
            if !distance.is_finite() {
                return Err(Error::NumericalOverflow {
                    computation: "Euclidean distance (rescale predictors)",
                });
            }
            distances.push((j, distance));
        }
        let compare = |a: &(usize, f64), b: &(usize, f64)| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0));
        if max_k < distances.len() {
            distances.select_nth_unstable_by(max_k, compare);
            distances.truncate(max_k);
        }
        distances.sort_unstable_by(compare);
        Ok(distances)
    }

    /// Write one query's counts directly into the preallocated table.
    pub fn write_counts<T: Count>(
        &mut self,
        labels: &[usize],
        k_values: &[usize],
        out: &mut Counts<T>,
        row: usize,
    ) -> Result<()> {
        self.running.fill(0);
        let mut k_idx = 0;
        for (depth, &(j, _)) in self.distances.iter().enumerate() {
            self.running[labels[j]] += 1;
            if depth + 1 == k_values[k_idx] {
                out.set(row, k_idx, &self.running)?;
                k_idx += 1;
                if k_idx == k_values.len() {
                    break;
                }
            }
        }
        Ok(())
    }
}

/// Integer storage for exact counts. Narrowing is checked when constructing the
/// table; the sampler widens values only as it reads them.
pub(crate) trait Count: Copy + Default {
    fn from_usize(value: usize) -> Result<Self>;
    fn as_usize(self) -> usize;
}

macro_rules! count_types {
    ($($ty:ty),+) => {$(
        impl Count for $ty {
            fn from_usize(value: usize) -> Result<Self> {
                Self::try_from(value).map_err(|_| Error::NumericalOverflow {
                    computation: "neighbour count value",
                })
            }

            fn as_usize(self) -> usize {
                self as usize
            }
        }
    )+};
}

count_types!(u8, u16, u32, usize);

/// Contiguous [candidate k][observation][class] counts. A likelihood evaluation
/// scans one candidate's entire block in observation order.
#[derive(Clone, Debug)]
pub(crate) struct Counts<T = usize> {
    pub data: Vec<T>,
    pub nrows: usize,
    pub nc: usize,
}

impl<T: Count> Counts<T> {
    pub fn new(nrows: usize, nk: usize, nc: usize) -> Result<Self> {
        let capacity = nrows
            .checked_mul(nk)
            .and_then(|n| n.checked_mul(nc))
            .ok_or(Error::NumericalOverflow {
                computation: "neighbour count dimensions",
            })?;
        capacity
            .checked_mul(size_of::<T>())
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or(Error::NumericalOverflow {
                computation: "neighbour count dimensions",
            })?;
        Ok(Self {
            data: vec![T::default(); capacity],
            nrows,
            nc,
        })
    }

    pub fn get(&self, row: usize, k_idx: usize) -> &[T] {
        let start = (k_idx * self.nrows + row) * self.nc;
        &self.data[start..start + self.nc]
    }

    pub fn for_k(&self, k_idx: usize) -> &[T] {
        let block = self.nrows * self.nc;
        &self.data[k_idx * block..(k_idx + 1) * block]
    }

    pub fn set(&mut self, row: usize, k_idx: usize, values: &[usize]) -> Result<()> {
        let start = (k_idx * self.nrows + row) * self.nc;
        let target = &mut self.data[start..start + self.nc];
        assert_eq!(values.len(), target.len());
        for (target, &value) in target.iter_mut().zip(values) {
            *target = T::from_usize(value)?;
        }
        Ok(())
    }
}

/// Width depends on the largest candidate k, which bounds every class count.
/// The usize fallback preserves support for all previously valid k values.
#[derive(Debug)]
pub(crate) enum TrainingCounts {
    U8(Counts<u8>),
    U16(Counts<u16>),
    U32(Counts<u32>),
    Usize(Counts<usize>),
}

impl TrainingCounts {
    pub fn new(nrows: usize, nk: usize, nc: usize, max_k: usize) -> Result<Self> {
        Ok(if u8::try_from(max_k).is_ok() {
            Self::U8(Counts::new(nrows, nk, nc)?)
        } else if u16::try_from(max_k).is_ok() {
            Self::U16(Counts::new(nrows, nk, nc)?)
        } else if u32::try_from(max_k).is_ok() {
            Self::U32(Counts::new(nrows, nk, nc)?)
        } else {
            Self::Usize(Counts::new(nrows, nk, nc)?)
        })
    }
}

pub(crate) fn training_counts(
    train: &[impl AsRef<[f64]>],
    labels: &[usize],
    nc: usize,
    k_values: &[usize],
) -> Result<TrainingCounts> {
    let mut out = TrainingCounts::new(train.len(), k_values.len(), nc, *k_values.last().unwrap())?;
    match &mut out {
        TrainingCounts::U8(table) => fill_counts(train, train, labels, k_values, true, table)?,
        TrainingCounts::U16(table) => fill_counts(train, train, labels, k_values, true, table)?,
        TrainingCounts::U32(table) => fill_counts(train, train, labels, k_values, true, table)?,
        TrainingCounts::Usize(table) => fill_counts(train, train, labels, k_values, true, table)?,
    }
    Ok(out)
}

fn fill_counts<T: Count>(
    query: &[impl AsRef<[f64]>],
    train: &[impl AsRef<[f64]>],
    labels: &[usize],
    k_values: &[usize],
    training: bool,
    out: &mut Counts<T>,
) -> Result<()> {
    let mut workspace = Workspace::new(train.len(), out.nc);
    for (i, point) in query.iter().enumerate() {
        workspace.nearest(
            point.as_ref(),
            train,
            training.then_some(i),
            *k_values.last().unwrap(),
        )?;
        workspace.write_counts(labels, k_values, out, i)?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn counts(
    query: &[impl AsRef<[f64]>],
    train: &[impl AsRef<[f64]>],
    labels: &[usize],
    nc: usize,
    k_values: &[usize],
    training: bool,
) -> Result<Counts> {
    let mut out = Counts::new(query.len(), k_values.len(), nc)?;
    fill_counts(query, train, labels, k_values, training, &mut out)?;
    Ok(out)
}
