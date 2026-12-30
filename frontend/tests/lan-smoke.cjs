const fs = require('node:fs'), path = require('node:path'), assert = require('node:assert/strict');
// Run after a static export. Serve only local assets and fixture responses, never a live school endpoint.
process.chdir(path.resolve(__dirname, "../.."));
const fromRoot = require("node:module").createRequire(path.resolve("runtime/qa/package.json"));
const { chromium, devices: profiles } = fromRoot("playwright-core");
const src = path.resolve('frontend/out'), base = 'https://childwatch.invalid';
const bench = require('../../runtime/benchmark_results.json'), manifest = require('../../datasets/dataset_manifest.json');
const sources = Array.from(fs.readFileSync('backend/app/api/training.py', 'utf8').matchAll(/"id": "([^"]+)",\s*"name": "([^"]+)"/g));
const dl = fs.existsSync('./datasets/download_status.json') ? require('../../datasets/download_status.json').datasets : {};
const datasets = sources.map(([, id, name]) => { const stats = manifest.audit_stats.per_dataset[id]; return { id, name, status: stats?.kept ? 'audited_ready' : dl[id]?.status ?? 'not_downloaded', clip_count: stats?.kept ?? 0, splits: stats?.splits ?? { train: 0, val: 0, locked_test: 0, cross_test: 0, fall_calib: 0 } }; });
const summary = { pending: 0, acknowledged: 0, confirmed_entry: 0, confirmed_violence: 0, false_positive: 0, uncertain: 0, playful: 0, total: 0, retention_days: 30 };
const counts = { positive: 0, negative: 0 };
const cam = { active: null, trial: null, previous_version: null, compare: {}, readiness: { days: 0, train: counts, holdout: counts, ready: false }, profile: {}, rows: [], excluded: {}, pending: [], policy: { environment: "qa", consent: false, reference: '', minimum: 5 }, geometry: { points: [], polygons: [], restricted: [], width_m: 0, depth_m: 0 }, geometry_meta: { version: 1, environment: 'qa', actor: '', at: 0, can_restore: false }, quiet: true, field: { days: [], false_red: 0, pending: 0, missed: 0, ready: false }, training_available: true };
const report = { rows: Array.from({ length: 7 }, (_, i) => ({ day: '2026-12-' + (23 + i), total: 0, red: 0, yellow: 0, confirmed_violence: 0, playful: 0, false_positive: 0, pending: 0, missed: 0, overdue: 0, acked_in_time: 0, ack_due: 0, waiting_ack: 0, limited: 0, offline_sec: 0, observed_sec: 0 })), days: 7, zones: [], waiting_delivery: 0, last_attempt_utc: null, shadow_days: 0, shadow_mode: true, model_version: 'qa' };
const admin = { username: 'test', role: 'admin', enabled: true, camera_access: true, clear_live: false, mfa: true };
const fixtures = { 'auth/me': { user: admin, mode: 'accounts', lan_route: 'none', capabilities: { upload_video: true, test_notification: true, train: true } }, 'events/alerts': [], 'duty/channels': { desk: true, channels: {} }, 'auth/users': [admin], 'auth/operators': [], 'audit': { valid: true, entries: [] }, 'duty': [], reports: report, 'stream/samples': { samples: [] }, 'events/page': { items: [], total: 0, open_count: 0, closed_count: 0, summary }, 'events/summary': summary, 'camera': cam, 'training/models': { models: [], benchmark_available: true, benchmark: bench, active_model_id: 'dual_stream_onnx' }, 'training/datasets': { datasets, audit_status: "verified", manifest_present: true, locked_test_sha256: manifest.locked_test_sha256 }, 'training/jobs': [], 'notifications/status': { channels: { ntfy: false, webhook: false, telegram: false }, enabled_count: 0, public_url_configured: false } };
const frame = { shadow_mode: false, stream_running: false, people_count: 0, active_pairs: 0, tamper_ok: true, alert_level: 'NORMAL', timestamp_utc: new Date().toISOString(), source_type: null, latest_event: null, fps_actual: 0, device_health: { ram_used_mb: 0, ram_total_mb: 0, gpu_temp_c: null } };
const forbidden = fs.readFileSync('backend/tests/test_e2e_audit.py', 'utf8').split('FORBIDDEN_UI_TERMS:')[1].split(')')[0].match(/"[^"]+"/g).map(s => JSON.parse(s));
async function launch() { return await chromium.launch({ executablePath: process.env.CHROME_PATH || (process.platform === "win32" ? "C:/Program Files/Google/Chrome/Application/chrome.exe" : undefined), headless: true, args: ['--disable-background-networking'] }); }
async function setup(browser, width, custom = {}) {
    const page = await browser.newPage(width === null ? undefined : { ...(typeof width === "number" ? { viewport: { width, height: 900 } } : profiles[width]), locale: "vi-VN", timezoneId: "Asia/Ho_Chi_Minh" });
    const errors = [], calls = [], sockets = [];
    page.setDefaultTimeout(10000);
    page.on('pageerror', e => { errors.push(e.message); console.log('JS ERROR', e.message); });
    page.on('response', r => { if (r.status() >= 400)
        errors.push([r.status(), new URL(r.url()).pathname]); });
    await page.routeWebSocket('**/*', ws => { if (ws.url().endsWith('/ws/live')) {
        sockets.push(ws);
        if (sockets.length === 1)
            ws.send(JSON.stringify(frame));
    }
    else
        ws.close(); });
    await page.route('**/*', async (r) => {
        const req = r.request(), u = new URL(req.url()), p = u.pathname;
        if (u.origin !== base)
            return r.abort();
        if (p.startsWith('/api/v1/')) {
            const k = p.slice(8);
            calls.push([req.method(), k, u.search]);
            if (Object.hasOwn(custom, k))
                return custom[k](r, req, u);
            if (req.method() === 'GET' && Object.hasOwn(fixtures, k))
                return r.fulfill({ json: fixtures[k] });
            return r.fulfill({ status: 404, json: { detail: 'missing fixture' } });
        }
        const file = path.resolve(src, '.' + p + (p.endsWith('/') ? 'index.html' : ''));
        if (!file.startsWith(src + path.sep) || !fs.existsSync(file))
            return r.fulfill({ status: 404, body: 'missing' });
        return r.fulfill({ path: file });
    });
    return { page, calls, errors, sockets };
}
const routes = ['/', '/events/', '/reports/', '/accounts/', '/training/'];
async function visit(page, route) {
    await page.goto(base + route, { waitUntil: 'load' });
    await page.locator('main h1').waitFor();
    await page.waitForTimeout(250);
}
async function measure(page) {
    return page.evaluate(async () => {
        const main = document.querySelector("main");
        const clipped = [...main.querySelectorAll('div,fieldset,section,button,[role="button"],article,form,header')].filter(e => e.clientWidth > 0 && e.scrollWidth - e.clientWidth > 3 && !['auto', 'scroll'].includes(getComputedStyle(e).overflowX)).slice(0, 6).map(e => [e.tagName, e.className.slice(0, 30), e.scrollWidth - e.clientWidth, e.innerText.slice(0, 20)]);
        const issues = (await window.axe.run({ runOnly: { type: 'tag', values: ['wcag2a', 'wcag2aa', 'wcag21aa'] } })).violations.map(v => [v.id, v.nodes.length, v.nodes[0].target[0]]);
        return { heading: main.querySelector('h1').innerText, x: document.documentElement.scrollWidth - innerWidth, mainX: main.scrollWidth - main.clientWidth, clipped, issues };
    });
}
async function devicesAndLogin(browser) {
    const id = "CW-LAN-QA-1", link = '/events/?id=' + id;
    const item = { event_id: id, origin: 'camera', shadow_mode: false, is_demo: false, level: 'RED_CONFIRMED', event_kind: 'restricted_entry', zone: { name: 'Vùng thử', count: 1, unknown_entry: false }, camera_id: 'CAM-01', review: { review_state: 'pending' }, timestamps: { onset_utc: '2026-12-29T02:00:00Z', sent_utc: '2026-12-29T02:00:00Z' }, privacy: { keyframes: [], protected_media: false, clip_state: 'building_async' } };
    const devices = ['Desktop Chrome', 'Pixel 7', 'iPhone 15'];
    const clients = await Promise.all(devices.map(async (d) => {
        let active = true, hasEvent = false;
        const c = await setup(browser, d, {
            'auth/me': r => r.fulfill({ json: { user: active ? { ...admin, role: 'operator' } : null, mode: 'accounts' } }),
            'auth/login': r => { active = true; return r.fulfill({ json: { mode: 'accounts', user: { ...admin, role: 'operator' } } }); },
            'events/alerts': r => r.fulfill({ json: hasEvent ? [{ event_id: id, event_kind: item.event_kind, onset_utc: item.timestamps.onset_utc, zone_name: item.zone.name }] : [] }),
            'events/page': r => r.fulfill({ json: hasEvent ? { ...fixtures['events/page'], items: [item], total: 1, open_count: 1 } : fixtures['events/page'] }),
            ['events/' + id]: r => r.fulfill({ json: item }),
            ['events/' + id + '/history']: r => r.fulfill({ json: [] }),
            ['events/' + id + '/review']: (r, req) => { const state = req.postDataJSON().review_state; return r.fulfill({ json: { ...item, review: { ...item.review, review_state: state, ack_by: 'test' } } }); }
        });
        const p = c.page;
        await p.addInitScript(device => {
            window.attempts = [];
            window.chimes = [];
            if (device === 'iPhone 15') {
                delete window.Notification;
            }
            else
                window.Notification = class {
                    static permission = 'granted';
                    constructor(title, o) { window.attempts.push(o.tag); if (device === 'Pixel 7')
                        throw new TypeError('test blocked constructor'); window.notification = this; }
                    close() { }
                };
            const Audio = window.AudioContext;
            window.AudioContext = class extends Audio {
                constructor() { super(); window.chimes.push(this.state); }
            };
        }, d);
        await visit(p, '/');
        assert.equal(c.sockets[0].url(), 'wss://childwatch.invalid/ws/live');
        await p.getByRole('button', { name: 'Bật chuông', exact: true }).click();
        await p.getByText('Chưa giám sát', { exact: true }).first().waitFor();
        return { ...c, d, expire() { active = false; }, emit() { hasEvent = true; c.sockets[0].send(JSON.stringify({ ...frame, latest_event: item })); } };
    }));
    clients.forEach(c => c.emit());
    await Promise.all(clients.map(async (c) => {
        const p = c.page;
        await p.getByText("Mở phiếu khẩn", { exact: true }).waitFor();
        await p.waitForTimeout(500);
        console.log(c.d, 'chromium', await p.getByText(/Thông báo trình duyệt ·/).innerText(), await p.evaluate(() => ({ width: window.innerWidth, notificationCalls: window.attempts.length, simulatedCreated: !!window.notification, audio: window.chimes, overflow: document.documentElement.scrollWidth - window.innerWidth })));
        const status = await p.getByText(/Thông báo trình duyệt ·/).innerText();
        assert(status.includes({ "Desktop Chrome": "Đã cấp quyền", "iPhone 15": "Thiết bị không hỗ trợ", "Pixel 7": "Không tạo được" }[c.d]));
        assert.equal(await p.evaluate(() => window.chimes.length), 1);
        if (c.d === 'Desktop Chrome') {
            await p.waitForFunction(() => !!window.notification);
            await p.evaluate(() => { window.notification.onclick(); });
        }
        else if (c.d === 'Pixel 7') {
            await p.getByText("Mở phiếu khẩn", { exact: true }).click();
        }
        else {
            c.expire();
            await p.goto(base + link);
            await p.locator('input[name=username]').fill('local-test');
            await p.locator('input[name=password]').fill('test-fixture-only');
            await p.getByRole("button", { name: "Đăng nhập", exact: true }).click();
        }
        await p.waitForURL(base + link);
        const modal = p.getByRole("dialog", { name: "Chi tiết sự kiện" });
        await modal.waitFor();
        await modal.getByText("Mã phiếu " + id).waitFor();
        await modal.getByRole('button', { name: 'Đã nhận', exact: true }).click();
        await modal.getByText('Đã nhận · Chờ kết luận', { exact: true }).waitFor();
        console.log(c.d, 'link and acknowledgment', new URL(p.url()).pathname, c.calls.filter(x => x[0] === 'POST').map(x => x[1]), 'JS/HTTP errors', c.errors);
        assert.equal(c.errors.length, 0);
    }));
    await Promise.all(clients.map(c => c.page.close()));
}
async function reopenVideo(browser) {
    const ctx = await browser.newPage();
    const raw = await ctx.evaluate(() => { let c = document.createElement('canvas'); c.width = 672; c.height = 384; let g = c.getContext('2d'); return ['#774433', '#225577', '#117733', '#992200'].map((rgb, i) => { g.fillStyle = rgb; g.fillRect(0, 0, c.width, c.height); g.fillStyle = 'white'; g.font = "36px sans-serif"; g.fillText("09:00:0" + i, 50, 100); return c.toDataURL('image/jpeg').split(',')[1]; }); });
    await ctx.close();
    const jpgs = raw.map(x => Buffer.from(x, 'base64'));
    const payload = n => Buffer.concat([...jpgs.slice(n * 2, n * 2 + 2).flatMap(j => [Buffer.from('--frame\r\nContent-Type: image/jpeg\r\nCache-Control: no-store\r\n\r\n'), j, Buffer.from('\r\n')]), Buffer.from('--frame--\r\n')]);
    const clients = await Promise.all(['Desktop Chrome', 'Pixel 7', 'iPhone 15'].map(async (d) => {
        let request = 0;
        const c = await setup(browser, d, { 'stream/mjpeg': r => r.fulfill({ headers: { 'cache-control': 'no-store' }, contentType: 'multipart/x-mixed-replace; boundary=frame', body: payload(request++) }) });
        await visit(c.page, '/');
        await c.page.getByText('Chưa giám sát', { exact: true }).first().waitFor();
        return { ...c, d };
    }));
    const emit = (c, stale = false) => c.sockets.at(-1).send(JSON.stringify({ ...frame, stream_running: true, source_type: 'rtsp', last_frame_utc: new Date(Date.now() - (stale ? 12000 : 0)).toISOString(), timestamp_utc: new Date().toISOString() }));
    await Promise.all(clients.map(async (c) => {
        const p = c.page;
        emit(c);
        const img = p.getByRole('img', { name: 'Hình ảnh giám sát trực tiếp' });
        await img.waitFor();
        await p.waitForFunction(() => document.querySelector('main img')?.naturalWidth === 672);
        const read = () => img.evaluate(el => [el.naturalWidth, el.naturalHeight, el.clientWidth, el.clientHeight, document.documentElement.scrollWidth - innerWidth]);
        const pixel = () => img.evaluate(el => { const cv = document.createElement("canvas"); const g = cv.getContext("2d"); g.drawImage(el, 0, 0); return Array.from(g.getImageData(0, 0, 1, 1).data); });
        const before = await pixel();
        const dims = await read();
        emit(c, true);
        await p.getByText('Đã mất tín hiệu', { exact: true }).first().waitFor();
        assert.equal(await img.count(), 0);
        await p.waitForTimeout(400);
        emit(c);
        await p.waitForFunction(() => document.querySelector('main img')?.naturalWidth === 672);
        await p.waitForTimeout(200);
        console.log(c.d, 'simulated MJPEG parts + stale frame at 12s + recovered', dims, '->', await read(), 'streams', c.calls.filter(x => x[1] === 'stream/mjpeg').length, 'errors', c.errors);
        assert.notDeepEqual(await pixel(), before);
        assert.equal(c.calls.filter(x => x[1] === 'stream/mjpeg').length, 2);
        assert.equal(c.errors.length, 0);
        await p.close();
    }));
}
async function reconnectAndFilter(browser) {
    const fakeEvent = (id, over = {}) => ({ event_id: id, origin: 'camera', shadow_mode: false, is_demo: false, review: { review_state: 'pending' }, event_kind: 'fight', level: 'RED_CONFIRMED', timestamps: { onset_utc: new Date().toISOString() }, ...over });
    const feed = (ws, e, silent = false) => ws.send(JSON.stringify({ ...frame, shadow_mode: silent, latest_event: e }));
    const clients = await Promise.all([1440, 375].map(async (w) => {
        const c = await setup(browser, w);
        const p = c.page;
        await p.addInitScript(() => {
            window.out = [];
            window.chimes = [];
            window.sounds = [];
            window.Notification = class {
                static permission = 'granted';
                constructor(title, opts) { this.tag = opts.tag; window.out.push(this); }
            };
            const Audio = window.AudioContext;
            window.AudioContext = class extends Audio {
                constructor() { super(); window.chimes.push(this.state); }
            };
        });
        await visit(p, '/');
        assert.equal(c.sockets.length, 1);
        assert.equal(c.sockets[0].url(), 'wss://childwatch.invalid/ws/live');
        await p.getByRole('button', { name: 'Bật chuông', exact: true }).click();
        await p.getByRole('button', { name: 'Tắt chuông', exact: true }).waitFor();
        c.width = w;
        return c;
    }));
    for (const [id, over, silent] of [['RED1', {}], ['RED1', {}], ['YEL1', { level: 'YELLOW_REVIEW' }], ['DEMO', { is_demo: true }], ['QUIET', { shadow_mode: true }, true], ['TECH', { event_kind: 'tamper', shadow_mode: true }, true], ['CLOSED', { review: { review_state: 'acknowledged' } }], ['MANUAL', { origin: 'manual' }], ['ZONE', { event_kind: 'restricted_entry', zone: { name: 'Thử', unknown_entry: false } }]]) {
        for (const c of clients)
            feed(c.sockets[0], fakeEvent(id, over), silent);
        await new Promise(r => setTimeout(r, 90));
    }
    for (const c of clients) {
        const res = await c.page.evaluate(() => ({ tags: window.out.map(x => x.tag), chimes: window.chimes }));
        console.log('client', c.width, 'mock WebSocket and Notification, AudioContext state at creation', res);
        assert.deepEqual(res.tags, ['childwatch-RED1', 'childwatch-TECH', 'childwatch-ZONE']);
        assert.equal(res.chimes.length, 3);
    }
    const a = clients[0], b = clients[1];
    await a.sockets[0].close({ code: 1000, reason: 'qa' });
    for (let i = 0; i < 60 && a.sockets.length < 2; i++)
        await a.page.waitForTimeout(100);
    assert.equal(a.sockets.length, 2);
    fixtures['events/alerts'] = ['RETURN1', 'MISSED'].map(id => ({ event_id: id, event_kind: 'fight', onset_utc: new Date().toISOString(), zone_name: null }));
    feed(a.sockets[1], fakeEvent('RETURN1'));
    await a.page.waitForTimeout(180);
    const n = await a.page.evaluate(() => window.out.length);
    feed(a.sockets[1], fakeEvent('RETURN2'));
    await a.page.waitForTimeout(180);
    console.log('reconnect counts before, immediately after, second new frame', 3, n, await a.page.evaluate(() => window.out.length));
    assert.equal(n, 5);
    assert.equal(await a.page.evaluate(() => window.out.length), 6);
    await visit(b.page, '/events/');
    await b.page.waitForTimeout(200);
    console.log('new live connections on /events', b.sockets.length - 1, 'errors', clients.map(c => c.errors));
    assert.equal(b.sockets.length, 2);
    assert(clients.every(c => !c.errors.length));
    await Promise.all(clients.map(c => c.page.close()));
}
async function sharedTabs(browser) {
    const ctx = await browser.newContext({ locale: 'vi-VN' });
    const clients = await Promise.all([1, 2].map(async (i) => {
        const c = await setup(ctx, null);
        const p = c.page;
        await p.addInitScript(() => { window.observed = []; window.Notification = class {
            static permission = 'granted';
            constructor(title, opts) { window.observed.push(opts.tag); }
        }; });
        await visit(p, '/');
        return c;
    }));
    await clients[0].page.getByRole("button", { name: "Bật chuông", exact: true }).click();
    await clients[1].page.getByRole("button", { name: "Tắt chuông", exact: true }).waitFor();
    const alerts = () => Promise.all(clients.map(c => c.page.evaluate(() => window.observed)));
    const ev = { event_id: "SAME", event_kind: "fight", onset_utc: new Date().toISOString(), zone_name: null };
    fixtures["events/alerts"] = [ev];
    const ping = () => Promise.all(clients.map(c => c.page.evaluate(() => window.dispatchEvent(new Event("online")))));
    await ping();
    await clients[0].page.waitForTimeout(450);
    assert.deepEqual((await alerts()).flat(), ['childwatch-SAME']);
    fixtures["events/alerts"] = [];
    await ping();
    await clients[0].page.waitForTimeout(300);
    for (const c of clients)
        await c.sockets[0].close({ code: 1000 });
    fixtures["events/alerts"] = [{ ...ev, event_id: "HTTP" }];
    await ping();
    await clients[0].page.waitForTimeout(500);
    console.log("2 tabs, WSS unavailable, HTTP recovery", await alerts());
    assert.deepEqual((await alerts()).flat().sort(), ['childwatch-HTTP', 'childwatch-SAME']);
    assert(clients.every(c => !c.errors.length));
    await ctx.close();
}
async function schoolMode(browser) {
    const { page, calls, errors } = await setup(browser, 1440, {
        'auth/me': r => r.fulfill({ json: { ...fixtures['auth/me'], capabilities: { upload_video: false, test_notification: false, train: false } } }),
        'notifications/status': r => r.fulfill({ json: { ...fixtures['notifications/status'], channels: { telegram: false, ntfy: true, webhook: false }, enabled_count: 1 } }),
        'camera': r => r.fulfill({ json: { ...cam, training_available: false } }),
        'training/datasets': r => r.fulfill({ json: { manifest_present: true, datasets: [], locked_test_sha256: null } })
    });
    await visit(page, '/');
    const upload = page.getByRole('button', { name: 'Tải video', exact: true });
    assert.equal(await upload.count(), 0);
    await visit(page, '/training/');
    await page.getByText(/Nâng cao ·/).click();
    const testButton = page.getByRole('button', { name: 'Gửi tin nhắn thử' });
    assert.equal(await testButton.count(), 0);
    console.log('UI audit claim with manifest present, no checksum or audit info:', await page.getByText("Chưa xác minh", { exact: true }).first().innerText());
    console.log('Sources in cross_test', manifest.split_counts.cross_test, 'visible values', await page.locator('tr').filter({ hasText: 'cross_test / dual_stream_fusion_best_f1' }).innerText());
    console.log('POST requests', calls.filter(c => c[0] === 'POST').length, 'errors', errors);
    await page.close();
}
async function roleChecks(browser) {
    const roles = [["operator", true], ["board", false], ["admin", false], ["operator", false], ["board", true]];
    await Promise.all(roles.map(async ([role, camera_access]) => {
        const user = { ...admin, role, camera_access };
        const { page, errors, calls } = await setup(browser, 375, { 'auth/me': r => r.fulfill({ json: { mode: 'accounts', user } }) });
        await visit(page, '/');
        console.log('role', role, 'camera', camera_access, 'landing', await page.locator("main h1").innerText(), 'menu', await page.locator('nav a').allInnerTexts(), 'buttons', await page.locator("main button").allInnerTexts(), 'errors', errors);
        if (!camera_access && role !== "operator")
            assert.equal(new URL(page.url()).pathname, "/reports/");
        if (!camera_access)
            assert(!calls.some(c => c[1].startsWith("events")));
        if (role !== 'admin') {
            await visit(page, '/training/');
            assert.equal(await page.locator("main h1").innerText(), "Chưa được cấp quyền");
            assert(!calls.some(c => c[1].startsWith("training")));
        }
        await page.close();
    }));
    const { page, errors, calls } = await setup(browser, 375);
    await visit(page, '/');
    const click = async (name) => page.getByRole('button', { name, exact: true }).click();
    await click("Đổi chế độ sáng tối");
    assert(await page.locator('html.dark').count());
    await click("Camera mạng");
    await page.getByLabel("Địa chỉ luồng camera").fill("invalid");
    await click("Bắt đầu");
    console.log('invalid source', await page.getByRole("status").last().innerText(), calls.filter(c => c[0] === 'POST'));
    await visit(page, '/events/');
    assert(await page.locator('html.dark').count());
    await click("Báo bỏ sót");
    assert(await page.getByRole("dialog").isVisible());
    await page.keyboard.press("Escape");
    await page.getByRole("dialog").waitFor({ state: 'hidden' });
    await page.getByLabel('Từ ngày').fill("2026-12-29");
    await page.getByLabel('Đến ngày').fill("2026-12-28");
    console.log('invalid dates', await page.locator('main [role=alert]').innerText());
    await click('Xóa bộ lọc');
    await page.getByText('Không có sự kiện khớp với bộ lọc.').waitFor();
    await visit(page, '/reports/');
    await page.getByLabel("Kỳ báo cáo").selectOption("14");
    await page.waitForTimeout(150);
    console.log('report requests', calls.filter(c => c[1] === 'reports'));
    await visit(page, '/training/');
    for (const name of ["Kiểm tra dữ liệu", "Thử bản mới", "Quyết định", "Duyệt ví dụ"])
        await page.getByRole("button", { name: new RegExp(name) }).click();
    await page.getByText(/Thiết lập camera · Khu vực/).click();
    await page.getByLabel("Tên vùng cấm").fill("Thử nghiệm");
    await page.getByText("Nhập điểm bằng bàn phím").click();
    for (const [x, y] of [[20, 30], [280, 30], [280, 210], [20, 210]]) {
        await page.locator("input[name=x]").fill(String(x));
        await page.locator("input[name=y]").fill(String(y));
        await click("Thêm điểm");
    }
    await click("Xem thử");
    console.log('preview ready', await page.getByRole('button', { name: 'Lưu vùng', exact: true }).isEnabled());
    console.log('dark, dialog, range validation, report period, learning steps, zone preview', errors, 'POSTs', calls.filter(c => c[0] === 'POST'));
    await page.close();
}
async function auditAndDuty(browser) {
    const opts = { ...fixtures['training/models'] };
    const metric = { precision: 1, f1: 1, recall: 1, roc_auc: 1, fpr: 0 };
    const states = [{ name: "both", samples: 2, confusion_matrix: [[1, 0], [0, 1]] }, { name: "empty", samples: 0, confusion_matrix: [[0, 0], [0, 0]] }, { name: "positive", samples: 1, confusion_matrix: [[0, 0], [0, 1]] }];
    opts.benchmark = Object.fromEntries(states.map(s => [s.name, { ...metric, ...s }]));
    const { page, errors } = await setup(browser, 375, {
        'auth/operators': r => r.fulfill({ json: ["one", "two"] }),
        'duty/channels': r => r.fulfill({ json: { desk: true, channels: { one: { route: "desk", group: 1 }, two: { route: "desk", group: 1 } } } }),
        'training/models': r => r.fulfill({ json: opts }),
        'training/datasets': r => r.fulfill({ json: { ...fixtures["training/datasets"], audit_status: 'overlap' } })
    });
    await visit(page, '/reports/');
    await page.getByLabel("Người trực chính").selectOption("one");
    await page.getByLabel("Người dự phòng").selectOption("two");
    await page.getByText(/Trùng kênh nhận/).waitFor();
    await page.getByText(/one thiếu kênh cá nhân/).waitFor();
    const training = async () => { await visit(page, '/training/'); await page.getByText(/Nâng cao ·/).click(); };
    await training();
    await page.getByText(/Có dữ liệu trùng giữa các tập/).waitFor();
    for (const [name, n] of [["both", 0], ["empty", 5], ["positive", 2]]) {
        const row = page.getByRole('row').filter({ has: page.getByText(name, { exact: true }) });
        const cells = await row.locator("td").allInnerTexts();
        assert(cells.length >= 7);
        assert.equal(cells.filter(t => t === "Không đủ dữ liệu").length, n);
    }
    opts.benchmark_available = false;
    opts.benchmark = null;
    await training();
    await page.getByText(/Chưa có số liệu đo/).first().waitFor();
    assert.equal(errors.length, 0);
    console.log('duty fallback, duplicated route, overlap, two classes, empty, single class and missing benchmark OK');
    await page.close();
}
async function routesAndAccessibility(browser) {
    console.log('Chrome', browser.version(), 'offline intercepted API + WebSocket, real static build, manifest & benchmark', datasets.length);
    await Promise.all([375, 768, 1440].map(async (w) => {
        const { page, errors } = await setup(browser, w);
        try {
            for (const route of routes) {
                await visit(page, route);
                await page.addScriptTag({ path: fromRoot.resolve("axe-core/axe.min.js") });
                const result = await measure(page);
                if (route === '/' || route === '/events/') {
                    const txt = (await page.locator("body").innerText()).toLowerCase();
                    result.forbidden = forbidden.filter(t => txt.includes(t));
                }
                assert.equal(result.x, 0);
                assert.equal(result.mainX, 0);
                assert.deepEqual(result.clipped, []);
                assert.deepEqual(result.issues, []);
                assert.deepEqual(result.forbidden || [], []);
                if (route === '/training/') {
                    await page.getByText(/Nâng cao ·/).click();
                    console.log('opened', w, JSON.stringify(await measure(page)), 'datasetRows', await page.locator("table").first().locator('tbody tr').count(), 'benchmarkRows', await page.locator("table").last().locator('tbody tr').count());
                    if (w === 1440)
                        console.log('cross_test', await page.locator("tr").filter({ hasText: 'cross_test / dual_stream_fusion_best_f1' }).innerText());
                }
            }
            assert.deepEqual(errors, []);
        }
        catch (e) {
            console.log('failure', w, e.message, errors, (await page.locator('body').innerText()).slice(0, 230));
            process.exitCode = 1;
        }
        finally {
            await page.close();
        }
    }));
}
(async () => {
    const browser = await launch();
    try {
        for (const scenario of [devicesAndLogin, reopenVideo, reconnectAndFilter, sharedTabs, schoolMode, roleChecks, auditAndDuty, routesAndAccessibility]) {
            fixtures["events/alerts"] = [];
            await scenario(browser);
            console.log("PASS", scenario.name);
        }
    }
    finally {
        await browser.close();
    }
})().catch(e => { console.error(e); process.exitCode = 1; });
