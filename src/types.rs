//! Predicates on `DataType` that the properties and case strategies share

use arrow_schema::{DataType, UnionMode};

/// Whether `dt` or any type nested in it satisfies `f`
///
/// # Example
///
/// ```
/// use arrow_pbt::types::{any_type, is_view};
/// use arrow_schema::{DataType, Field};
/// use std::sync::Arc;
/// let t = DataType::List(Arc::new(Field::new("item", DataType::Utf8View, true)));
/// assert!(any_type(&t, &is_view));
/// ```
pub fn any_type(dt: &DataType, f: &dyn Fn(&DataType) -> bool) -> bool {
    f(dt)
        || match dt {
            DataType::List(c)
            | DataType::LargeList(c)
            | DataType::ListView(c)
            | DataType::LargeListView(c)
            | DataType::FixedSizeList(c, _)
            | DataType::Map(c, _) => any_type(c.data_type(), f),
            DataType::Struct(fs) => fs.iter().any(|x| any_type(x.data_type(), f)),
            DataType::Union(fs, _) => fs.iter().any(|(_, x)| any_type(x.data_type(), f)),
            DataType::Dictionary(_, v) => any_type(v, f),
            DataType::RunEndEncoded(_, v) => any_type(v.data_type(), f),
            _ => false,
        }
}

/// `Utf8View` and `BinaryView`
///
/// # Example
///
/// ```
/// use arrow_pbt::types::is_view;
/// use arrow_schema::DataType;
/// assert!(is_view(&DataType::BinaryView));
/// assert!(!is_view(&DataType::Binary));
/// ```
pub fn is_view(dt: &DataType) -> bool {
    matches!(dt, DataType::Utf8View | DataType::BinaryView)
}

/// Whether `dt` holds a dictionary that `concat` and `interleave` combine
/// without merging its values: one whose values are not primitive, `Utf8`,
/// `LargeUtf8`, `Binary` or `LargeBinary`, which `should_merge_dictionary_values`
/// in arrow-select merges, or any dictionary below a union, whose children
/// `MutableArrayData` concatenates
///
/// # Example
///
/// ```
/// use arrow_pbt::types::has_unmerged_dict;
/// use arrow_schema::{DataType, Field, UnionFields, UnionMode};
/// let dict = |v| DataType::Dictionary(Box::new(DataType::Int8), Box::new(v));
/// assert!(has_unmerged_dict(&dict(DataType::Utf8View)));
/// assert!(!has_unmerged_dict(&dict(DataType::Utf8)));
/// let fields = UnionFields::try_new([0], [Field::new("a", dict(DataType::Utf8), true)]).unwrap();
/// assert!(has_unmerged_dict(&DataType::Union(fields, UnionMode::Sparse)));
/// ```
pub fn has_unmerged_dict(dt: &DataType) -> bool {
    let merged = |v: &DataType| {
        v.is_primitive()
            || matches!(
                v,
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary
            )
    };
    let is_dict = |d: &DataType| matches!(d, DataType::Dictionary(..));
    any_type(dt, &|d| match d {
        DataType::Dictionary(_, v) => !merged(v),
        DataType::Union(fs, _) => fs.iter().any(|(_, f)| any_type(f.data_type(), &is_dict)),
        _ => false,
    })
}

/// A union with no fields
///
/// # Example
///
/// ```
/// use arrow_pbt::types::is_empty_union;
/// use arrow_schema::{DataType, UnionFields, UnionMode};
/// assert!(is_empty_union(&DataType::Union(UnionFields::empty(), UnionMode::Dense)));
/// assert!(!is_empty_union(&DataType::Int32));
/// ```
pub fn is_empty_union(dt: &DataType) -> bool {
    matches!(dt, DataType::Union(fs, _) if fs.is_empty())
}

/// A union in sparse mode
///
/// # Example
///
/// ```
/// use arrow_pbt::types::is_sparse_union;
/// use arrow_schema::{DataType, UnionFields, UnionMode};
/// assert!(is_sparse_union(&DataType::Union(UnionFields::empty(), UnionMode::Sparse)));
/// assert!(!is_sparse_union(&DataType::Union(UnionFields::empty(), UnionMode::Dense)));
/// ```
pub fn is_sparse_union(dt: &DataType) -> bool {
    matches!(dt, DataType::Union(_, UnionMode::Sparse))
}
