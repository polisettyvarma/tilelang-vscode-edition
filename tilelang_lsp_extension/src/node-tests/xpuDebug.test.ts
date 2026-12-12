import * as assert from 'assert/strict';
import * as path from 'path';
import { test } from 'node:test';
import { buildXpuDebugConfiguration, resolveDebugBackend, XpuDebugOptions } from '../xpuDebug';

const baseOptions: XpuDebugOptions = {
    scriptPath: '/workspace with space/kernel.py',
    pythonPath: '/opt/python env/bin/python',
    cwd: '/workspace with space',
    debugDir: '/workspace with space/.tlsp/debug',
    scriptArgs: ['--value', 'hello world'],
    deviceDebug: true,
    gdbPath: '/opt/intel/oneapi/debugger/latest/bin/gdb-oneapi',
    serverModuleRoot: '/repo root',
    inheritedPythonPath: '/existing',
    extraEnv: { PYTHONPATH: '/custom', CUSTOM: 'value' },
};

test('builds a cppdbg launch of the runner under gdb-oneapi', () => {
    const config = buildXpuDebugConfiguration(baseOptions);
    assert.equal(config.type, 'cppdbg');
    assert.equal(config.request, 'launch');
    assert.equal(config.MIMode, 'gdb');
    assert.equal(config.miDebuggerPath, '/opt/intel/oneapi/debugger/latest/bin/gdb-oneapi');
    assert.equal(config.program, '/opt/python env/bin/python');
    assert.deepEqual(config.args, [
        '-m',
        'tlsp.debug',
        '--debug-dir',
        '/workspace with space/.tlsp/debug',
        '--backend',
        'xpu',
        '--',
        '/workspace with space/kernel.py',
        '--value',
        'hello world',
    ]);
    assert.deepEqual(config.environment, [
        { name: 'PYTHONUNBUFFERED', value: '1' },
        { name: 'TILELANG_DISABLE_CACHE', value: '1' },
        { name: 'TILELANG_ENABLE_IR_SPAN', value: '1' },
        { name: 'ZET_ENABLE_PROGRAM_DEBUGGING', value: '1' },
        { name: 'PYTHONPATH', value: ['/repo root', '/custom', '/existing'].join(path.delimiter) },
        { name: 'CUSTOM', value: 'value' },
    ]);
    assert.equal(config.stopAtEntry, false);
    assert.equal(config.setupCommands[0].text, 'set breakpoint pending on');
    assert.equal('breakOnLaunch' in config, false);
});

test('forwards line-only mode and lets extraEnv override the debug defaults', () => {
    const config = buildXpuDebugConfiguration({
        ...baseOptions,
        deviceDebug: false,
        extraEnv: { ZET_ENABLE_PROGRAM_DEBUGGING: '0' },
    });
    assert.deepEqual(config.args.slice(4, 7), ['--backend', 'xpu', '--no-device-debug']);
    const zet = (config.environment as Array<{ name: string; value: string }>).filter(
        (entry) => entry.name === 'ZET_ENABLE_PROGRAM_DEBUGGING'
    );
    assert.deepEqual(zet, [{ name: 'ZET_ENABLE_PROGRAM_DEBUGGING', value: '0' }]);
});

test('auto backend follows the script target; explicit settings win', () => {
    assert.equal(resolveDebugBackend('auto', '@tilelang.jit(target="xpu")'), 'xpu');
    assert.equal(resolveDebugBackend(undefined, "kernel.compile(M=1, target='xpu')"), 'xpu');
    assert.equal(resolveDebugBackend('auto', '# <typecheck> M=1024, target=xpu'), 'xpu');
    assert.equal(resolveDebugBackend('auto', 'tilelang.compile(f, target={"kind": "xpu", "arch": "bmg"})'), 'xpu');
    assert.equal(resolveDebugBackend('auto', '@tilelang.jit(target="cuda")'), 'cuda');
    assert.equal(resolveDebugBackend('auto', '@tilelang.jit\ndef kernel(): pass'), 'cuda');
    assert.equal(resolveDebugBackend('auto', 'target="xpu_like"'), 'cuda');
    assert.equal(resolveDebugBackend(' XPU ', '@tilelang.jit(target="cuda")'), 'xpu');
    assert.equal(resolveDebugBackend('cuda', '@tilelang.jit(target="xpu")'), 'cuda');
});
