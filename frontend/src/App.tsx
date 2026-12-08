import React, { useEffect, useState } from 'react'

type TabId = 'report' | 'feed' | 'staff' | 'verify'

interface FeedItem {
  item_id: string
  category: string
  campus_zone: string
  found_at: string
  redacted_summary: string
  thumbnail_url: string
}

interface QuarantineItem {
  item_id: string
  category: string
  status: string
  quarantine_reasons: string[]
  redacted_text: string
  mean_ocr_confidence: number
  public_preview_path: string
  masked_boxes: number[][]
  staff_notes: string
}

interface ClaimMatch {
  ticket_id: string
  item_id: string
  category: string
  campus_zone: string
  redacted_summary: string
  challenge_questions: string[]
}

interface VerifyOutcome {
  ticket_id: string
  item_id: string
  passed: boolean
  score: number
  injection_detected: boolean
  verdict_reason: string
  qr_token: string | null
}

const CAMPUS_ZONES = [
  { name: 'Main Library', lat: 37.4275, lon: -122.1697, x: 90, y: 65 },
  { name: 'Science Quad', lat: 37.4288, lon: -122.1725, x: 210, y: 55 },
  { name: 'Student Union', lat: 37.4262, lon: -122.1681, x: 155, y: 125 },
  { name: 'Engineering Hall', lat: 37.4295, lon: -122.1742, x: 275, y: 115 },
]

const CATEGORIES = [
  'Wallet',
  'ID Card',
  'Electronics',
  'Keys',
  'Water Bottle',
  'Umbrella',
  'Financial',
  'Medical',
]

function DeterministicQRMatrix({ token }: { token: string }) {
  const size = 21
  const cells: boolean[] = []
  let hash = 2166136261
  for (let i = 0; i < token.length; i += 1) {
    hash ^= token.charCodeAt(i)
    hash = Math.imul(hash, 16777619)
  }
  for (let r = 0; r < size; r += 1) {
    for (let c = 0; c < size; c += 1) {
      const inFinderTL = r < 7 && c < 7
      const inFinderTR = r < 7 && c >= size - 7
      const inFinderBL = r >= size - 7 && c < 7
      if (inFinderTL || inFinderTR || inFinderBL) {
        const lr = r % (size - 7)
        const lc = c % (size - 7)
        const border = lr === 0 || lr === 6 || lc === 0 || lc === 6
        const center = lr >= 2 && lr <= 4 && lc >= 2 && lc <= 4
        cells.push(border || center)
      } else {
        const seed = hash ^ (r * 31 + c * 17)
        cells.push((seed & 1) === 1)
      }
    }
  }

  return (
    <svg
      width="176"
      height="176"
      viewBox={`0 0 ${size} ${size}`}
      role="img"
      aria-label="Signed recovery QR pass"
    >
      <rect width={size} height={size} fill="#ffffff" />
      {cells.map((filled, idx) =>
        filled ? (
          <rect
            key={idx}
            x={idx % size}
            y={Math.floor(idx / size)}
            width={1}
            height={1}
            fill="#0f172a"
          />
        ) : null,
      )}
    </svg>
  )
}

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('report')

  // Report state
  const [reportMode, setReportMode] = useState<'found' | 'lost'>('found')
  const [category, setCategory] = useState<string>('Wallet')
  const [campusZone, setCampusZone] = useState<string>('Main Library')
  const [pinLat, setPinLat] = useState<number>(37.4275)
  const [pinLon, setPinLon] = useState<number>(-122.1697)
  const [pinSvg, setPinSvg] = useState<{ x: number; y: number }>({ x: 90, y: 65 })
  const [timestamp, setTimestamp] = useState<string>(
    new Date().toISOString().slice(0, 16),
  )
  const [note, setNote] = useState<string>('')
  const [photoFile, setPhotoFile] = useState<File | null>(null)
  const [vaultMotif, setVaultMotif] = useState<string>('')
  const [vaultCardLast4, setVaultCardLast4] = useState<string>('')
  const [vaultSerialLast4, setVaultSerialLast4] = useState<string>('')
  const [reportBanner, setReportBanner] = useState<{
    kind: 'info' | 'ok' | 'err'
    text: string
  } | null>(null)

  // Public feed
  const [feedItems, setFeedItems] = useState<FeedItem[]>([])

  // Staff quarantine & QR scanner
  const [quarantineItems, setQuarantineItems] = useState<QuarantineItem[]>([])
  const [staffBanner, setStaffBanner] = useState<string | null>(null)
  const [scanTokenInput, setScanTokenInput] = useState<string>('')
  const [scanResult, setScanResult] = useState<string | null>(null)

  // Claimant verification
  const [activeClaim, setActiveClaim] = useState<ClaimMatch | null>(null)
  const [claimReply, setClaimReply] = useState<string>('')
  const [verifyOutcome, setVerifyOutcome] = useState<VerifyOutcome | null>(null)
  const [verifyError, setVerifyError] = useState<string | null>(null)

  const refreshFeed = async () => {
    const res = await fetch('/api/items/feed')
    if (res.ok) {
      setFeedItems(await res.json())
    }
  }

  const refreshQuarantine = async () => {
    const res = await fetch('/api/privacy/quarantine')
    if (res.ok) {
      setQuarantineItems(await res.json())
    }
  }

  useEffect(() => {
    if (activeTab === 'feed') void refreshFeed()
    if (activeTab === 'staff') void refreshQuarantine()
  }, [activeTab])

  const handleMapClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    const relX = ((e.clientX - rect.left) / rect.width) * 340
    const relY = ((e.clientY - rect.top) / rect.height) * 180
    setPinSvg({ x: Math.round(relX), y: Math.round(relY) })
    setPinLat(Number((37.425 + (1 - relY / 180) * 0.005).toFixed(5)))
    setPinLon(Number((-122.175 + (relX / 340) * 0.008).toFixed(5)))

    let nearest = CAMPUS_ZONES[0]
    let bestDist = Infinity
    for (const z of CAMPUS_ZONES) {
      const d = Math.hypot(z.x - relX, z.y - relY)
      if (d < bestDist) {
        bestDist = d
        nearest = z
      }
    }
    setCampusZone(nearest.name)
  }

  const handleSubmitReport = async (e: React.FormEvent) => {
    e.preventDefault()
    setReportBanner(null)

    if (reportMode === 'found') {
      const form = new FormData()
      form.append('category', category)
      form.append('campus_zone', campusZone)
      form.append('lat', String(pinLat))
      form.append('lon', String(pinLon))
      form.append('found_at', new Date(timestamp).toISOString())
      form.append('note', note)
      form.append('vault_motif', vaultMotif)
      form.append('vault_card_last4', vaultCardLast4)
      form.append('vault_serial_last4', vaultSerialLast4)
      if (photoFile) form.append('file', photoFile)

      const res = await fetch('/api/items/found', { method: 'POST', body: form })
      if (!res.ok) {
        setReportBanner({ kind: 'err', text: 'Failed to submit found item.' })
        return
      }
      const data = await res.json()
      setReportBanner({
        kind: data.quarantined ? 'info' : 'ok',
        text: data.quarantined
          ? `Submitted (${data.item_id}) -> Held in QUARANTINED_REVIEW for staff approval.`
          : `Submitted (${data.item_id}) -> Indexed in Public Found Feed.`,
      })
      return
    }

    const res = await fetch('/api/claims/match', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        category,
        description: note || `${category} lost near ${campusZone}`,
        campus_zone: campusZone,
        lat: pinLat,
        lon: pinLon,
        lost_at: new Date(timestamp).toISOString(),
      }),
    })
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: 'No matching item found.' }))
      setReportBanner({ kind: 'err', text: err.detail || 'No matching item found.' })
      return
    }
    const matched: ClaimMatch = await res.json()
    setActiveClaim(matched)
    setVerifyOutcome(null)
    setVerifyError(null)
    setActiveTab('verify')
  }

  const handleStaffReview = async (
    itemId: string,
    decision: 'APPROVE' | 'REMASK' | 'REJECT',
  ) => {
    setStaffBanner(null)
    const body =
      decision === 'REMASK'
        ? {
            staff_id: 'staff-console',
            decision,
            extra_mask_boxes: [[12, 12, 60, 40]],
            notes: 'Applied extra mask box',
          }
        : { staff_id: 'staff-console', decision, notes: `Staff ${decision}` }

    const res = await fetch(`/api/privacy/quarantine/${itemId}/review`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
    if (res.ok) {
      const updated = await res.json()
      setStaffBanner(`Item ${itemId} -> ${updated.status}`)
      await refreshQuarantine()
    }
  }

  const handleScanQR = async (e: React.FormEvent) => {
    e.preventDefault()
    setScanResult(null)
    const res = await fetch('/api/recovery/scan-qr', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ token: scanTokenInput.trim(), staff_id: 'staff-desk' }),
    })
    const data = await res.json()
    if (!res.ok) {
      setScanResult(`Error: ${data.detail || 'Invalid QR token'}`)
      return
    }
    setScanResult(`Ticket ${data.ticket_id} closed as ${data.status} (${data.ledger_event.event_type}).`)
  }

  const handleVerifyClaim = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!activeClaim) return
    setVerifyError(null)
    const res = await fetch(`/api/claims/${activeClaim.ticket_id}/verify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ claimant_reply: claimReply }),
    })
    if (!res.ok) {
      setVerifyError('Verification request failed.')
      return
    }
    const outcome: VerifyOutcome = await res.json()
    setVerifyOutcome(outcome)
    if (outcome.qr_token) {
      setScanTokenInput(outcome.qr_token)
    }
  }

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="app-title">
          <span>The Lost &amp; Found Detective</span>
          <span className="badge-local">100% Local Stack</span>
        </div>
        <nav className="nav-tabs" aria-label="Primary views">
          <button
            type="button"
            className={`nav-tab ${activeTab === 'report' ? 'active' : ''}`}
            onClick={() => setActiveTab('report')}
          >
            Report
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === 'feed' ? 'active' : ''}`}
            onClick={() => setActiveTab('feed')}
          >
            Found Feed
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === 'staff' ? 'active' : ''}`}
            onClick={() => setActiveTab('staff')}
          >
            Quarantine
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === 'verify' ? 'active' : ''}`}
            onClick={() => setActiveTab('verify')}
          >
            Verify &amp; QR
          </button>
        </nav>
      </header>

      {activeTab === 'report' && (
        <section className="card">
          <h2>Report Lost / Found Item</h2>
          <div className="btn-row" style={{ marginBottom: '12px' }}>
            <button
              type="button"
              className={`btn ${reportMode === 'found' ? 'btn-primary' : ''}`}
              onClick={() => setReportMode('found')}
            >
              I Found an Item
            </button>
            <button
              type="button"
              className={`btn ${reportMode === 'lost' ? 'btn-primary' : ''}`}
              onClick={() => setReportMode('lost')}
            >
              I Lost an Item
            </button>
          </div>

          <form className="form-grid" onSubmit={handleSubmitReport}>
            <label>
              Category
              <select value={category} onChange={(e) => setCategory(e.target.value)}>
                {CATEGORIES.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </label>

            <label>
              Timestamp
              <input
                type="datetime-local"
                value={timestamp}
                onChange={(e) => setTimestamp(e.target.value)}
              />
            </label>

            <label>
              Description / Note
              <textarea
                rows={2}
                placeholder={
                  reportMode === 'found'
                    ? 'e.g. Brown leather wallet near library desk'
                    : 'e.g. Lost brown leather wallet near Main Library'
                }
                value={note}
                onChange={(e) => setNote(e.target.value)}
              />
            </label>

            {reportMode === 'found' && (
              <>
                <label>
                  Photo Upload (Redacted Locally)
                  <input
                    type="file"
                    accept="image/*"
                    onChange={(e) => setPhotoFile(e.target.files?.[0] ?? null)}
                  />
                </label>
                <label>
                  Hidden Vault: Sticker / Motif (Staff Vault Only)
                  <input
                    type="text"
                    placeholder="e.g. rocket-cat"
                    value={vaultMotif}
                    onChange={(e) => setVaultMotif(e.target.value)}
                  />
                </label>
                <label>
                  Hidden Vault: Card Last 4 (Staff Vault Only)
                  <input
                    type="text"
                    placeholder="e.g. 4477"
                    value={vaultCardLast4}
                    onChange={(e) => setVaultCardLast4(e.target.value)}
                  />
                </label>
                <label>
                  Hidden Vault: Serial Last 4 (Staff Vault Only)
                  <input
                    type="text"
                    placeholder="e.g. 9182"
                    value={vaultSerialLast4}
                    onChange={(e) => setVaultSerialLast4(e.target.value)}
                  />
                </label>
              </>
            )}

            <div>
              <div style={{ fontSize: '0.85rem', color: 'var(--muted)', marginBottom: '6px' }}>
                Campus Map Pin: <strong>{campusZone}</strong> ({pinLat}, {pinLon})
              </div>
              <div className="map-box">
                <svg
                  viewBox="0 0 340 180"
                  width="100%"
                  style={{ display: 'block', cursor: 'crosshair' }}
                  onClick={handleMapClick}
                >
                  <rect width="340" height="180" fill="#0f172a" />
                  <path d="M0 90 H340 M170 0 V180" stroke="#1e293b" strokeWidth="2" />
                  {CAMPUS_ZONES.map((z) => (
                    <g key={z.name}>
                      <rect
                        x={z.x - 42}
                        y={z.y - 16}
                        width={84}
                        height={32}
                        rx={6}
                        fill="#1e293b"
                        stroke="#334155"
                      />
                      <text
                        x={z.x}
                        y={z.y + 4}
                        textAnchor="middle"
                        fill="#cbd5e1"
                        fontSize="9"
                      >
                        {z.name}
                      </text>
                    </g>
                  ))}
                  <circle cx={pinSvg.x} cy={pinSvg.y} r={7} fill="#38bdf8" stroke="#ffffff" strokeWidth="2" />
                </svg>
              </div>
            </div>

            <button type="submit" className="btn btn-primary">
              {reportMode === 'found' ? 'Submit Found Item' : 'Find My Item'}
            </button>
          </form>

          {reportBanner && (
            <div className={`alert alert-${reportBanner.kind}`}>{reportBanner.text}</div>
          )}
        </section>
      )}

      {activeTab === 'feed' && (
        <section className="card">
          <div className="btn-row" style={{ justifyContent: 'space-between', marginBottom: '12px' }}>
            <h2 style={{ margin: 0 }}>Public Found Feed</h2>
            <button type="button" className="btn" onClick={() => void refreshFeed()}>
              Refresh
            </button>
          </div>
          {feedItems.length === 0 ? (
            <p style={{ color: 'var(--muted)' }}>
              No approved public items yet. Sensitive items remain hidden in Quarantine until staff review.
            </p>
          ) : (
            <div className="feed-grid">
              {feedItems.map((item) => (
                <article key={item.item_id} className="card" style={{ marginBottom: 0 }}>
                  <img
                    className="thumb-img"
                    src={item.thumbnail_url}
                    alt={`Redacted ${item.category}`}
                  />
                  <div style={{ marginTop: '8px', display: 'flex', justifyContent: 'space-between' }}>
                    <strong>{item.category}</strong>
                    <span className="status-pill pill-ok">{item.campus_zone}</span>
                  </div>
                  <p style={{ fontSize: '0.82rem', color: 'var(--muted)', margin: '6px 0' }}>
                    Found: {new Date(item.found_at).toLocaleString()}
                  </p>
                  <p style={{ fontSize: '0.86rem', margin: 0 }}>{item.redacted_summary}</p>
                </article>
              ))}
            </div>
          )}
        </section>
      )}

      {activeTab === 'staff' && (
        <>
          <section className="card">
            <div className="btn-row" style={{ justifyContent: 'space-between', marginBottom: '12px' }}>
              <h2 style={{ margin: 0 }}>Staff Quarantine Console</h2>
              <button type="button" className="btn" onClick={() => void refreshQuarantine()}>
                Refresh Queue
              </button>
            </div>
            {staffBanner && <div className="alert alert-ok">{staffBanner}</div>}
            {quarantineItems.length === 0 ? (
              <p style={{ color: 'var(--muted)' }}>Quarantine queue is clear.</p>
            ) : (
              quarantineItems.map((item) => (
                <div key={item.item_id} className="card" style={{ background: 'var(--surface-alt)' }}>
                  <div className="quarantine-row">
                    <img
                      className="thumb-img"
                      src={`/api/privacy/quarantine/${item.item_id}/thumbnail`}
                      alt={`Quarantined ${item.category}`}
                    />
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', gap: '8px' }}>
                        <strong>
                          {item.category} ({item.item_id})
                        </strong>
                        <span className="status-pill pill-warn">{item.status}</span>
                      </div>
                      <p style={{ fontSize: '0.82rem', color: 'var(--muted)' }}>
                        Reasons: {item.quarantine_reasons.join(', ')} | OCR Conf:{' '}
                        {item.mean_ocr_confidence}
                      </p>
                      <p style={{ fontSize: '0.86rem' }}>{item.redacted_text}</p>
                      <div className="btn-row">
                        <button
                          type="button"
                          className="btn btn-success"
                          onClick={() => void handleStaffReview(item.item_id, 'APPROVE')}
                        >
                          Approve
                        </button>
                        <button
                          type="button"
                          className="btn"
                          onClick={() => void handleStaffReview(item.item_id, 'REMASK')}
                        >
                          Re-mask
                        </button>
                        <button
                          type="button"
                          className="btn btn-danger"
                          onClick={() => void handleStaffReview(item.item_id, 'REJECT')}
                        >
                          Reject
                        </button>
                      </div>
                    </div>
                  </div>
                </div>
              ))
            )}
          </section>

          <section className="card">
            <h3>Desk QR Pickup Scanner</h3>
            <form className="form-grid" onSubmit={handleScanQR}>
              <label>
                Signed QR Token
                <input
                  type="text"
                  placeholder="Paste claimant QR token..."
                  value={scanTokenInput}
                  onChange={(e) => setScanTokenInput(e.target.value)}
                />
              </label>
              <button type="submit" className="btn btn-primary">
                Scan &amp; Mark Recovered
              </button>
            </form>
            {scanResult && <div className="alert alert-info">{scanResult}</div>}
          </section>
        </>
      )}

      {activeTab === 'verify' && (
        <section className="card">
          <h2>Claimant Ownership Verification</h2>
          {!activeClaim ? (
            <p style={{ color: 'var(--muted)' }}>
              Submit a Lost Item report on the Report tab to start ownership verification.
            </p>
          ) : (
            <>
              <div className="alert alert-info" style={{ marginBottom: '12px' }}>
                <div>
                  <strong>Matched Item:</strong> {activeClaim.category} ({activeClaim.item_id}) at{' '}
                  {activeClaim.campus_zone}
                </div>
                <div style={{ marginTop: '4px' }}>
                  <strong>Summary:</strong> {activeClaim.redacted_summary}
                </div>
              </div>

              <div style={{ marginBottom: '12px' }}>
                <strong>Verification Questions:</strong>
                <ul style={{ margin: '6px 0', paddingLeft: '18px' }}>
                  {activeClaim.challenge_questions.map((q) => (
                    <li key={q}>{q}</li>
                  ))}
                </ul>
              </div>

              <form className="form-grid" onSubmit={handleVerifyClaim}>
                <label>
                  Your Answer
                  <textarea
                    rows={2}
                    placeholder="Provide your distinguishing details..."
                    value={claimReply}
                    onChange={(e) => setClaimReply(e.target.value)}
                  />
                </label>
                <button type="submit" className="btn btn-primary">
                  Submit Verification Answer
                </button>
              </form>

              {verifyError && <div className="alert alert-err">{verifyError}</div>}

              {verifyOutcome && !verifyOutcome.passed && (
                <div className="alert alert-err">
                  {verifyOutcome.verdict_reason} (Score: {verifyOutcome.score})
                </div>
              )}

              {verifyOutcome && verifyOutcome.passed && verifyOutcome.qr_token && (
                <div className="qr-pass" style={{ marginTop: '14px' }}>
                  <strong>Signed Recovery QR Pass</strong>
                  <DeterministicQRMatrix token={verifyOutcome.qr_token} />
                  <div style={{ fontSize: '0.82rem' }}>
                    Ticket: <strong>{verifyOutcome.ticket_id}</strong> | Item:{' '}
                    <strong>{verifyOutcome.item_id}</strong>
                  </div>
                  <div className="token-box">{verifyOutcome.qr_token}</div>
                </div>
              )}
            </>
          )}
        </section>
      )}
    </div>
  )
}
