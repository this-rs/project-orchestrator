fn main() {
    console_error_panic_hook::set_once();
    // Leptos has no executor before it is mounted.
    wasm_bindgen_futures::spawn_local(async {
        // The words come first: nothing is drawn in a language, then in another.
        po_front::texts::open().await;
        po_front::nav::detect_mode().await;
        leptos::mount::mount_to_body(po_front::app::App);
    });
}
