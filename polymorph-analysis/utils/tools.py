import os


LINUX_ORKNEY_PREFIX = '/mnt/orkney/'
LINUX_SCAPA_PREFIX = '/mnt/scapa/'
LINUX_SEPARATOR = '/'
WINDOWS_ORKNEY_PREFIX = 'U:\\'
WINDOWS_SCAPA_PREFIX = 'Z:\\'
WINDOWS_SEPARATOR = '\\'


def fix_path_prefix(fp):

    if os.name == 'posix':
        fp = fp.replace(WINDOWS_ORKNEY_PREFIX, LINUX_ORKNEY_PREFIX)
        fp = fp.replace(WINDOWS_SCAPA_PREFIX, LINUX_SCAPA_PREFIX)
        fp = fp.replace(WINDOWS_SEPARATOR, LINUX_SEPARATOR)
    elif os.name == 'nt':
        fp = fp.replace(LINUX_ORKNEY_PREFIX, WINDOWS_ORKNEY_PREFIX)
        fp = fp.replace(LINUX_SCAPA_PREFIX, WINDOWS_SCAPA_PREFIX)
        fp = fp.replace(LINUX_SEPARATOR, WINDOWS_SEPARATOR)
    return fp