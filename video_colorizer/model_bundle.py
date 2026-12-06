class ModelBundleCancelled(RuntimeError):
    def __init__(self, completed, current_name=None):
        self.completed = completed
        self.current_name = current_name
        message = "Model bundle download cancelled."
        if current_name:
            message += " Cancelled during {}.".format(current_name)
        super().__init__(message)


def install_model_bundle(
    installers, progress_cb=None, cancel_check=None,
):
    results = []
    total = len(installers)
    for index, (name, installer) in enumerate(installers, 1):
        if cancel_check and cancel_check():
            raise ModelBundleCancelled(results, name)
        if progress_cb:
            progress_cb(name, index, total, 0, None)

        def report_progress(downloaded, size, model_name=name, item_index=index):
            if progress_cb:
                progress_cb(model_name, item_index, total, downloaded, size)

        try:
            path = installer(report_progress, cancel_check)
        except Exception as exc:
            if cancel_check and cancel_check():
                raise ModelBundleCancelled(results, name) from exc
            results.append({"name": name, "error": str(exc)})
        else:
            results.append({"name": name, "path": path})
        if progress_cb:
            progress_cb(name, index, total, None, None)
    return results
