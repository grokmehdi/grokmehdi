import {useState} from 'react';
import {MonitorDown, X} from 'lucide-react';
import {usePWAInstall} from './usePWAInstall';

export function PWAInstallButton() {
  const {isInstallable, isInstalled, isIOS, install} = usePWAInstall();
  const [showGuide, setShowGuide] = useState(false);

  // Hide once already launched from an installed shortcut/standalone window
  if (isInstalled) {
    return null;
  }

  const onClick = async () => {
    if (isInstallable) {
      await install();
      return;
    }
    setShowGuide(true);
  };

  return (
    <>
      <button
        type="button"
        onClick={() => void onClick()}
        className="flex items-center gap-1 bg-neutral-900 hover:bg-neutral-800 border border-neutral-800 px-2.5 sm:px-3 py-1.5 rounded-lg text-xs text-neutral-200 cursor-pointer transition-colors whitespace-nowrap"
        title="ساخت میانبر و نصب روی سیستم یا گوشی"
      >
        <MonitorDown size={14} />
        <span className="hidden sm:inline">نصب میانبر</span>
      </button>

      {showGuide && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4"
          onClick={() => setShowGuide(false)}
        >
          <div
            dir="rtl"
            className="w-full max-w-sm rounded-2xl bg-neutral-900 border border-neutral-800 p-5 text-neutral-100 shadow-2xl flex flex-col gap-3"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-semibold">ساخت میانبر روی دسکتاپ یا گوشی</h3>
              <button
                type="button"
                onClick={() => setShowGuide(false)}
                className="p-1 rounded-lg text-neutral-400 hover:text-neutral-100 hover:bg-neutral-800 cursor-pointer"
                aria-label="بستن"
              >
                <X size={16} />
              </button>
            </div>

            {isIOS ? (
              <ol className="text-xs text-neutral-300 leading-6 list-decimal pr-4 space-y-1">
                <li>در Safari روی دکمه‌ی <strong>Share</strong> (اشتراک‌گذاری) بزنید.</li>
                <li>گزینه‌ی <strong>Add to Home Screen</strong> را انتخاب کنید.</li>
                <li>روی <strong>Add</strong> بزنید تا آیکون برنامه روی صفحه اصلی قرار بگیرد.</li>
              </ol>
            ) : (
              <div className="flex flex-col gap-2.5 text-xs text-neutral-300 leading-6">
                <div>
                  <p className="font-medium text-neutral-100 mb-1">از طریق مرورگر (Chrome / Edge):</p>
                  <p className="text-neutral-400">
                    در نوار آدرس مرورگر روی آیکون نصب (کنار ستاره) بزنید، یا منوی مرورگر ←{' '}
                    <span className="text-neutral-200">Install / Add to Home Screen</span> را انتخاب کنید.
                  </p>
                </div>
                <div className="rounded-xl bg-neutral-950 border border-neutral-800 p-3">
                  <p className="font-medium text-neutral-100 mb-1">میانبر مستقیم ویندوز:</p>
                  <p className="text-neutral-400">
                    در پوشه‌ی پروژه روی فایل <code className="text-indigo-300">create-shortcut.bat</code> دوبار کلیک کنید تا آیکون <strong>Avatar 3D</strong> مستقیم روی دسکتاپ ساخته شود (با کلیک روی آن برنامه به‌صورت خودکار اجرا و باز می‌شود).
                  </p>
                </div>
              </div>
            )}

            <button
              type="button"
              onClick={() => setShowGuide(false)}
              className="mt-1 w-full rounded-xl bg-indigo-600 hover:bg-indigo-500 py-2 text-xs font-medium text-white cursor-pointer transition-colors"
            >
              متوجه شدم
            </button>
          </div>
        </div>
      )}
    </>
  );
}
