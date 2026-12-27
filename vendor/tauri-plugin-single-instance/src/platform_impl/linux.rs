// Copyright 2019-2023 Tauri Programme within The Commons Conservancy
// SPDX-License-Identifier: Apache-2.0
// SPDX-License-Identifier: MIT

#[cfg(feature = "semver")]
use crate::semver_compat::semver_compat_string;

use crate::{SingleInstanceCallback, manage_instance_lock};
use std::future::Future;
use tauri::{
    AppHandle, Resource, Runtime,
    plugin::{self, TauriPlugin},
};
use zbus::{Connection, ObjectPath, connection::Builder, interface, names::WellKnownName};

// Keep Tauri's worker available while a synchronous caller waits.
fn sync_section<T>(call: impl FnOnce() -> T) -> T {
    use tokio::runtime::{Handle, RuntimeFlavor};
    if Handle::try_current().is_ok_and(|rt| rt.runtime_flavor() == RuntimeFlavor::MultiThread) {
        tokio::task::block_in_place(call)
    } else {
        call()
    }
}

// Poll setup and teardown outside any existing Tokio context. With zbus
// default-rt, zruntime's shared helper continues to drive the connection
// after this thread returns. InstanceLock owns it until teardown.
fn wait<T: Send>(request: impl Future<Output = T> + Send) -> T {
    sync_section(|| {
        std::thread::scope(|scope| {
            scope
                .spawn(move || tauri::async_runtime::block_on(request))
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        })
    })
}

/// Owns the D-Bus name, released when the app exits (see [`crate::destroy`]).
struct InstanceLock {
    connection: Connection,
    name: WellKnownName<'static>,
}

impl Resource for InstanceLock {}

impl Drop for InstanceLock {
    fn drop(&mut self) {
        let _ = wait(self.connection.release_name(&self.name));
    }
}

struct SingleInstanceDBus<R: Runtime> {
    callback: Box<SingleInstanceCallback<R>>,
    app_handle: AppHandle<R>,
}

#[interface(name = "org.SingleInstance.DBus")]
impl<R: Runtime> SingleInstanceDBus<R> {
    fn execute_callback(&mut self, argv: Vec<String>, cwd: String) {
        sync_section(|| (self.callback)(&self.app_handle, argv, cwd));
    }
}

pub fn init<R: Runtime>(
    callback: Box<SingleInstanceCallback<R>>,
    dbus_id: Option<String>,
) -> TauriPlugin<R> {
    plugin::Builder::new("single-instance")
        .setup(move |app, _api| {
            let mut dbus_name = dbus_id.unwrap_or_else(|| app.config().identifier.clone());
            dbus_name.push_str(".SingleInstance");

            #[cfg(feature = "semver")]
            {
                dbus_name.push('_');
                dbus_name.push_str(semver_compat_string(&app.package_info().version).as_str());
            }

            let mut dbus_path = dbus_name.replace('.', "/").replace('-', "_");
            if !dbus_path.starts_with('/') {
                dbus_path = format!("/{dbus_path}");
            }

            let single_instance_dbus = SingleInstanceDBus {
                callback,
                app_handle: app.clone(),
            };

            // zbus 6 defers validation to build(). A malformed app identifier
            // must still fail setup even when no session bus is available.
            let name = WellKnownName::try_from(dbus_name)?;
            let path = ObjectPath::try_from(dbus_path)?;
            let builder = Builder::session()
                .name(&name)
                .replace_existing_names(false)
                .allow_name_replacements(false)
                .serve_at(&path, single_instance_dbus);
            match wait(builder.build()) {
                Ok(connection) => {
                    manage_instance_lock(app, InstanceLock { connection, name });
                }
                Err(zbus::Error::NameTaken) => {
                    let argv: Vec<_> = std::env::args_os()
                        .map(|arg| arg.to_string_lossy().into_owned())
                        .collect();
                    let cwd = std::env::current_dir().unwrap_or_default();
                    wait(async {
                        let bus = Connection::session().await?;
                        bus.call_method(
                            Some(&name),
                            &path,
                            Some("org.SingleInstance.DBus"),
                            "ExecuteCallback",
                            &(argv, cwd.to_string_lossy().as_ref()),
                        )
                        .await
                    })
                    .map_err(|error| {
                        format!("failed to forward arguments to the running instance: {error}")
                    })?;
                    // Exit successfully only after the primary accepted the arguments.
                    app.cleanup_before_exit();
                    std::process::exit(0);
                }
                Err(error) => {
                    // Without a session bus there is no way to find other instances.
                    tracing::warn!(
                        "single-instance: D-Bus session bus unavailable, launching normally: {error}"
                    );
                    return Ok(());
                }
            }

            Ok(())
        })
        .build()
}
