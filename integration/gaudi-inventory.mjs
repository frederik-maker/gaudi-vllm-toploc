// Host-side Gaudi 2 input to the FLOP hardwareReady check. No signer or writes.
// The worker must separately verify signed measurement and device binding.
import { execFile } from 'node:child_process'
import { readFile } from 'node:fs/promises'
import { promisify } from 'node:util'
import { pathToFileURL } from 'node:url'

const exec = promisify(execFile)
const pciRoot = '/sys/bus/pci/devices/'
const hex = /^0x[0-9a-f]{64}$/

async function readPci(bus) {
  const values = await Promise.all(['vendor', 'device'].map(
    part => readFile(pciRoot + bus + '/' + part, 'utf8')
  ))
  return values.map(v => v.trim().toLowerCase())
}

// Narrow initial scope: the complete set visible to hl-smi on a dedicated host.
// No serial numbers, UUIDs or driver credentials in the CLI output.
export async function parseDevices(csv, pci = readPci) {
  const lines = csv.trim().split(/\r?\n/)
  if (!csv.trim() || lines.length > 8) throw new Error('Expected 1 to 8 Gaudi 2 cards')
  const buses = new Set()
  const indices = new Set()
  const devices = []
  for (const line of lines) {
    const cells = line.split(',').map(s => s.trim())
    const [index, name, memory, address] = cells
    if (cells.length !== 4 || !/^(0|[1-9]\d?)$/.test(index) ||
        !/^[\x20-\x7e]{1,64}$/.test(name) || !/^[1-9]\d{0,6}$/.test(memory) ||
        Number(memory) > 1048576 ||
        !/^[a-f\d]{4}:[a-f\d]{2}:[01][a-f\d]\.[0-7]$/i.test(address)) {
      throw new Error('Invalid hl-smi inventory row')
    }
    const bus = address.toLowerCase()
    if (buses.has(bus) || indices.has(index)) throw new Error('Duplicate device')
    indices.add(index)
    buses.add(bus)
    const [vendor, device] = await pci(bus)
    if (vendor !== '0x1da3' || device !== '0x1020') {
      throw new Error('Unqualified PCI vendor or device')
    }
    devices.push({index: Number(index), bus, name, memory_mib: Number(memory), pci_device_id: device})
  }
  if (devices.some(d => d.name !== devices[0].name || d.memory_mib !== devices[0].memory_mib)) {
    throw new Error('Mixed devices or inconsistent reported memory')
  }
  return devices.sort((a, b) => a.index - b.index)
}

export async function readGaudi2() {
  const {stdout} = await exec('hl-smi', [
    '--query-aip=index,name,memory.total,bus_id', '--format=csv,noheader,nounits'
  ], {encoding: 'utf8', timeout: 5000, maxBuffer: 16384, env: {...process.env, LC_ALL: 'C'}})
  return parseDevices(stdout)
}

export function inventoryV2(devices) {
  const {name, memory_mib, pci_device_id} = devices[0]
  return 'flop.gpu-inventory.v2:' + JSON.stringify({
    gpus: [{name, count: devices.length, memory_mib, pci_device_id}]
  })
}

// Proposed seam for a worker with @polkadot/api. Pass its real registry and
// blake2AsHex from @polkadot/util-crypto. Never infer null from missing evidence.
// A matching inventory is necessary but insufficient for device attestation.
export function checkDeclaration({devices, fingerprint, finalized, registry, blake2AsHex}) {
  if (typeof finalized !== 'string' || !hex.test(finalized) ||
      (fingerprint !== null && (typeof fingerprint !== 'string' || !hex.test(fingerprint)))) {
    throw new Error('Missing declaration or invalid fingerprint')
  }
  const remark = Buffer.from(inventoryV2(devices), 'utf8')
  const encoded = registry.createType('(Bytes,Option<H256>)',
    ['0x' + remark.toString('hex'), fingerprint]).toU8a()
  if (blake2AsHex(encoded, 256) !== finalized) {
    throw new Error('Gaudi inventory differs from finalized declaration')
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  try {
    const devices = await readGaudi2()
    console.log(JSON.stringify({scope: 'local observation', declaration_verified: false,
      candidate_remark: inventoryV2(devices)}))
  } catch {
    console.error('Cannot verify local Gaudi 2 inventory. Check hl-smi, Linux PCI sysfs and card type.')
    process.exitCode = 1
  }
}
