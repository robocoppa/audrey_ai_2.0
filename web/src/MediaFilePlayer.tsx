import { useEffect, useRef, useState } from "react";

import { getFileDownloadUrl, isMediaTime, type AudreyFile } from "./api";
import "./MediaFilePlayer.css";

type MediaFile = Pick<AudreyFile, "id" | "filename" | "kind" | "source_freed_at" | "source_url">;

type PlayerProps = { file: MediaFile; initialSeconds?: number };

export function MediaFilePlayer({ file, initialSeconds }: PlayerProps) {
  return <Player key={JSON.stringify([file.id, initialSeconds])} file={file} initialSeconds={initialSeconds} />;
}

function Player({ file, initialSeconds }: PlayerProps) {
  const player = useRef<HTMLMediaElement | null>(null);
  const pendingSeek = useRef(initialSeconds);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const label = file.kind === "audio" ? "Audio" : "Video";
  const src = file.source_freed_at ? undefined : `/api/files/${encodeURIComponent(file.id)}/media`;
  useEffect(() => {
    const media = player.current;
    if (!media || !src) return;
    // React can run cleanup and setup again with the same element.
    if (!media.hasAttribute("src")) media.src = src;
    return () => {
      media.pause();
      media.removeAttribute("src");
      media.load();
    };
  }, [src]);

  if (file.source_freed_at) return <div className="file-media-player file-media-unavailable" role="status">
    <p>Playback unavailable. The original file was removed to free storage. The saved summary and transcript are still available.</p>
    {file.source_url ? <>
      <p>You can open the source website, or upload a saved copy to play it here.</p>
      <a className="file-artifact-download" href={file.source_url} target="_blank" rel="noopener noreferrer">Open source website</a>
    </> : <p>Upload the original again to play it here.</p>}
  </div>;

  const props = {
    controls: true,
    preload: "metadata",
    src,
    "aria-label": `${label} player for ${file.filename}`,
    onLoadedMetadata: () => {
      const media = player.current;
      const seconds = pendingSeek.current;
      pendingSeek.current = undefined;
      if (media && isMediaTime(seconds)) {
        if (Number.isFinite(media.duration) && seconds >= media.duration && seconds !== 0) {
          setError("The saved playback position is unavailable.");
        } else {
          media.currentTime = seconds;
        }
      }
      setLoading(false);
    },
    onCanPlay: () => setLoading(false),
    onError: () => {
      setLoading(false);
      const code = player.current?.error?.code;
      setError(code === 4 ? "This browser cannot play this file’s format. You can download the original instead."
        : code === 3 ? "This browser could not decode the file. You can download the original instead."
          : "Playback is unavailable. The file may no longer be available, or its format may not be supported by your browser.");
    },
  };
  return <div className="file-media-player">
    {file.kind === "audio" ? <audio ref={(node) => { player.current = node; }} {...props} />
      : <video ref={(node) => { player.current = node; }} {...props} playsInline />}
    {loading && !error ? <p className="file-media-status" role="status">Loading {label.toLowerCase()} preview…</p> : null}
    {error ? <p className="file-media-error" role="alert">{error}</p> : null}
    <a className="file-artifact-download" href={getFileDownloadUrl(file.id)} download={file.filename}
      aria-label={`Download original ${file.filename}`}>Download original</a>
  </div>;
}
