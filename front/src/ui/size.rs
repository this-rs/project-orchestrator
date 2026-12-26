use wasm_bindgen::prelude::*;

use crate::texts;

/// `2.4 MB`, as the language on the screen writes it: `2,4 Mo`.
pub fn size(bytes: u64) -> String {
    let (n, unit) = in_units(bytes);
    let options = js_sys::Object::new();
    let set = |name: &str, value: JsValue| js_sys::Reflect::set(&options, &name.into(), &value);
    let told = [
        set("style", "unit".into()),
        set("unit", unit.into()),
        set("unitDisplay", "short".into()),
        set("maximumFractionDigits", if n < 10.0 { 1 } else { 0 }.into()),
    ];
    let fallback = format!("{n:.1} {unit}");
    if told.iter().any(Result::is_err) {
        return fallback;
    }
    let language = js_sys::Array::of1(&texts::current().language.tag.into());
    let format = js_sys::Intl::NumberFormat::new(&language, &options).format();
    let said = format.call1(&JsValue::UNDEFINED, &n.into());
    said.ok().and_then(|it| it.as_string()).unwrap_or(fallback)
}

/// What the unit is called for the browser.
fn in_units(bytes: u64) -> (f64, &'static str) {
    const K: f64 = 1024.0;
    let n = bytes as f64;
    match n {
        n if n < K => (n, "byte"),
        n if n < K * K => (n / K, "kilobyte"),
        n if n < K * K * K => (n / (K * K), "megabyte"),
        n => (n / (K * K * K), "gigabyte"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_size_is_said_in_the_unit_that_fits_it() {
        assert_eq!(in_units(0), (0.0, "byte"));
        assert_eq!(in_units(1023), (1023.0, "byte"));
        assert_eq!(in_units(1536), (1.5, "kilobyte"));
        assert_eq!(in_units(5 << 20), (5.0, "megabyte"));
        assert_eq!(in_units(3 << 30), (3.0, "gigabyte"));
    }
}
