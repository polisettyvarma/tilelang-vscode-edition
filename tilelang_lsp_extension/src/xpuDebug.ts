import * as path from 'path';
import type { DebugConfiguration } from 'vscode';
import { buildDebugEnvironment, buildRunnerArgs } from './cudaDebug';

export type DebugBackend = 'cuda' | 'xpu';

export const DEFAULT_GDB_ONEAPI_PATH = '/opt/intel/oneapi/debugger/latest/bin/gdb-oneapi';

export interface XpuDebugOptions {
    scriptPath: string;
    pythonPath: string;
    cwd: string;
    debugDir: string;
    scriptArgs: string[];
    deviceDebug: boolean;
    /** Absolute path of gdb-oneapi (Intel Distribution for GDB). */
    gdbPath: string;
    serverModuleRoot?: string;
    inheritedPythonPath?: string;
    extraEnv?: Record<string, string>;
}

// `target="xpu"` / `target='xpu'` in a jit decorator or compile call, or
// `target=xpu` in a `# <typecheck>` directive (the LSP's target sources).
const XPU_TARGET = /\btarget\s*=\s*(?:["']xpu["']|xpu\b)|["']kind["']\s*:\s*["']xpu["']/;

/** Pick the debug backend: an explicit setting wins, 'auto' reads the script's target. */
export function resolveDebugBackend(setting: string | undefined, sourceText: string): DebugBackend {
    const configured = (setting ?? 'auto').trim().toLowerCase();
    if (configured === 'cuda' || configured === 'xpu') {
        return configured;
    }
    return XPU_TARGET.test(sourceText) ? 'xpu' : 'cuda';
}

/**
 * Launch configuration for the C/C++ extension's 'cppdbg' adapter with
 * gdb-oneapi. ZET_ENABLE_PROGRAM_DEBUGGING=1 makes Level Zero expose the GPU
 * to the debugger; the runner adds -g -O0 (or -gline-tables-only).
 */
export function buildXpuDebugConfiguration(options: XpuDebugOptions): DebugConfiguration {
    const environment = buildDebugEnvironment(options, { ZET_ENABLE_PROGRAM_DEBUGGING: '1' });
    return {
        type: 'cppdbg',
        request: 'launch',
        name: `TileLang XPU: ${path.basename(options.scriptPath)}`,
        program: options.pythonPath,
        args: buildRunnerArgs(options, 'xpu'),
        cwd: options.cwd,
        environment,
        stopAtEntry: false,
        externalConsole: false,
        MIMode: 'gdb',
        miDebuggerPath: options.gdbPath,
        setupCommands: [
            {
                text: 'set breakpoint pending on',
                description: 'Resolve breakpoints when dynamically loaded TileLang kernels appear',
                ignoreFailures: false,
            },
        ],
    };
}
