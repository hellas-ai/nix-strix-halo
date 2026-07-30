# Cluster-wide view over the strix-halo nodes: one dashboard, all nodes.
# Metric selectors are parameterized so the same dashboard works for any
# deployment of the cluster (node naming, fabric NIC naming, node count).
{
  glib,
  uid ? "strix-halo-cluster",
  title ? "Strix Halo Cluster",
  instancePattern ? "strix-.*",
  # The fabric is RDMA/RoCE, whose traffic never touches netdev byte counters;
  # match the HCA (InfiniBand device) name instead and read its port counters.
  fabricHcaPattern ? "mlx5.*",
  lanDevicePattern ? "eno.*",
  expectedNodes ? 4,
  vllmJob ? "vllm",
}:
let
  inherit (glib)
    dashboard
    timeseries
    stat
    table
    target
    instantTarget
    ;

  p = instancePattern;

  # vLLM engines come and go with the workload, so every panel here must be
  # legible with zero engines up: gaps instead of bridged lines, "none"
  # instead of "N/A", and 0 engines is a neutral state rather than an alert.
  v = "job=\"${vllmJob}\",instance=~\"${p}\"";
  vllmSeries = timeseriesArgs: timeseries (timeseriesArgs // { spanNulls = false; });
  quantile =
    q: metric:
    "histogram_quantile(${q}, sum by (le, instance, model_name) (rate(vllm:${metric}_bucket{${v}}[$__rate_interval])))";

  green = {
    color = "green";
    value = null;
  };
  warnAbove = value: {
    color = "orange";
    inherit value;
  };
  critAbove = value: {
    color = "red";
    inherit value;
  };

  # Helpers for the node status table's field overrides.
  byName = name: properties: {
    matcher = {
      id = "byName";
      options = name;
    };
    inherit properties;
  };
  prop = id: value: { inherit id value; };
  valueMap = options: [
    {
      type = "value";
      inherit options;
    }
  ];
  upDownMap = valueMap {
    "0" = {
      text = "Down";
      color = "red";
    };
    "1" = {
      text = "Up";
      color = "green";
    };
  };
  linkThresholds = prop "thresholds" {
    mode = "absolute";
    steps = [
      {
        color = "red";
        value = null;
      }
      {
        color = "green";
        value = 1;
      }
    ];
  };

  # Per-node status queries feed the header table: instant, table format,
  # aggregated down to a bare instance label so Grafana joins them into one
  # row per node. label_replace drops the :port from the instance label.
  nodeCol = q: instantTarget ''label_replace(${q}, "instance", "$1", "instance", "(.+):[0-9]+")'';
in
dashboard {
  inherit uid title;
  description = "Cluster-wide view across the strix-halo nodes (generated from nix-strix-halo, do not edit in the UI).";
  tags = [
    "strix-halo"
    "cluster"
  ];
  rows = [
    {
      title = "Cluster Overview";
      height = 6;
      placements = [
        {
          x = 0;
          w = 15;
          panel = table {
            title = "Nodes";
            description = "One row per node (${toString expectedNodes} expected). Status is the node-exporter up{} series: when a node's scrape fails the row shows Down and the other columns go blank. Link columns count ports in state ACTIVE. USB4 link speed is not exported yet, so that column is a placeholder.";
            targets = [
              (nodeCol "max by (instance) (up{job=\"node\",instance=~\"${p}\"})")
              (nodeCol "count by (instance) (node_infiniband_state_id{device=~\"usb4_rdma.*\",instance=~\"${p}\"} == 4)")
              (nodeCol "0 * max by (instance) (up{job=\"node\",instance=~\"${p}\"})")
              (nodeCol "count by (instance) (node_infiniband_state_id{device=~\"${fabricHcaPattern}\",instance=~\"${p}\"} == 4)")
              (nodeCol "count by (instance) (node_network_up{device=~\"${lanDevicePattern}\",instance=~\"${p}\"} == 1)")
              (nodeCol "max by (instance) (amd_npu_up{instance=~\"${p}\"})")
              (nodeCol "max by (instance) (node_hwmon_temp_celsius{instance=~\"${p}\"})")
              (nodeCol "max by (instance) (node_load1{instance=~\"${p}\"})")
            ];
            columns = [
              {
                from = "instance";
                to = "Node";
              }
              {
                from = "Value";
                to = "Status";
              }
              {
                from = "Value 2";
                to = "USB4";
              }
              {
                from = "Value 3";
                to = "USB4 speed";
              }
              {
                from = "Value 4";
                to = "InfiniBand";
              }
              {
                from = "Value 5";
                to = "Ethernet";
              }
              {
                from = "Value 6";
                to = "NPU";
              }
              {
                from = "Value 7";
                to = "Temp";
              }
              {
                from = "Value 8";
                to = "Load";
              }
            ];
            overrides = [
              (byName "Status" [ (prop "mappings" upDownMap) ])
              (byName "USB4" [
                (prop "unit" "short")
                (prop "decimals" 0)
                linkThresholds
              ])
              (byName "USB4 speed" [
                (prop "mappings" (valueMap {
                  "0" = {
                    text = "n/a";
                    color = "text";
                  };
                }))
              ])
              (byName "InfiniBand" [
                (prop "unit" "short")
                (prop "decimals" 0)
                linkThresholds
              ])
              (byName "Ethernet" [
                (prop "unit" "short")
                (prop "decimals" 0)
                linkThresholds
              ])
              (byName "NPU" [ (prop "mappings" upDownMap) ])
              (byName "Temp" [
                (prop "unit" "celsius")
                (prop "decimals" 0)
                (prop "thresholds" {
                  mode = "absolute";
                  steps = [
                    green
                    (warnAbove 80)
                    (critAbove 95)
                  ];
                })
              ])
              (byName "Load" [ (prop "decimals" 1) ])
            ];
          };
        }
        {
          x = 15;
          w = 9;
          y = 0;
          h = 2;
          panel = stat {
            title = "Cluster APU Power";
            targets = [ (target "sum(node_hwmon_power_average_watt{instance=~\"${p}\"})" "PPT") ];
            unit = "watt";
            decimals = 0;
          };
        }
        {
          x = 15;
          w = 9;
          y = 2;
          h = 2;
          panel = stat {
            title = "Avg CPU Utilization";
            targets = [
              (target "100 * (1 - avg(rate(node_cpu_seconds_total{mode=\"idle\",instance=~\"${p}\"}[$__rate_interval])))" "cpu")
            ];
            unit = "percent";
            decimals = 0;
            thresholds = [
              green
              (warnAbove 70)
              (critAbove 90)
            ];
          };
        }
        {
          x = 15;
          w = 9;
          y = 4;
          h = 2;
          panel = stat {
            title = "Avg GPU Activity";
            targets = [
              (target "avg(amd_smu_activity_percent{domain=\"gfx\",instance=~\"${p}\"})" "gfx")
            ];
            unit = "percent";
            decimals = 0;
          };
        }
      ];
    }
    {
      title = "Utilization";
      panels = [
        (timeseries {
          title = "CPU Frequency & Utilization";
          description = "Per-node CPU utilization on the left axis, average core frequency on the right axis.";
          targets = [
            (target "100 * (1 - avg by (instance) (rate(node_cpu_seconds_total{mode=\"idle\",instance=~\"${p}\"}[$__rate_interval])))" "{{instance}} util")
            (target "avg by (instance) (node_cpu_scaling_frequency_hertz{instance=~\"${p}\"})" "{{instance}} freq")
          ];
          unit = "percent";
          min = 0;
          overrides = [
            {
              matcher = {
                id = "byRegexp";
                options = " freq$";
              };
              properties = [
                {
                  id = "unit";
                  value = "hertz";
                }
                {
                  id = "custom.axisPlacement";
                  value = "right";
                }
                {
                  id = "custom.fillOpacity";
                  value = 0;
                }
              ];
            }
          ];
        })
        (timeseries {
          title = "Memory Usage";
          description = "System memory used. The GPU shares unified memory with the CPU (the GTT carve-out is part of system RAM), and neither the GPU nor the NPU exports a separate memory-usage metric, so this is the whole memory picture.";
          targets = [
            (target "100 * (1 - node_memory_MemAvailable_bytes{instance=~\"${p}\"} / node_memory_MemTotal_bytes{instance=~\"${p}\"})" "{{instance}} system")
          ];
          unit = "percent";
          min = 0;
          max = 100;
        })
      ];
    }
    {
      title = "SMU";
      panels = [
        (timeseries {
          title = "Power";
          description = "Package power (PPT, summed across GPUs) alongside the SMU power domains; the per-core cpu_core breakdown is filtered out.";
          targets = [
            (target "sum by (instance) (node_hwmon_power_average_watt{instance=~\"${p}\"})" "{{instance}} PPT")
            (target "amd_smu_power_watts{instance=~\"${p}\",domain=~\"socket|gfx|cpu_cores|ipu\"}" "{{instance}} {{domain}}")
          ];
          unit = "watt";
          min = 0;
        })
        (timeseries {
          title = "Thermals";
          description = "CPU Tctl and GPU edge from hwmon (max per node) plus the SMU thermal domains. The amdxdna driver exports no NPU temperature.";
          targets = [
            (target "max by (instance, label) (node_hwmon_temp_celsius{instance=~\"${p}\"} * on (chip, sensor, instance) group_left (label) node_hwmon_sensor_label{instance=~\"${p}\",label=~\"Tctl|edge\"})" "{{instance}} {{label}}")
            (target "amd_smu_temperature_celsius{instance=~\"${p}\"}" "{{instance}} {{domain}}")
          ];
          unit = "celsius";
        })
        (timeseries {
          title = "Clocks";
          description = "CPU core frequency, GPU sclk (max per node), and NPU MP-NPU/H clocks on one chart.";
          targets = [
            (target "avg by (instance) (node_cpu_scaling_frequency_hertz{instance=~\"${p}\"})" "{{instance}} cpu")
            (target "max by (instance) (node_hwmon_freq_freq_mhz{sensor=\"sclk\",instance=~\"${p}\"}) * 1e6" "{{instance}} gfx")
            (target "amd_npu_clock_hertz{instance=~\"${p}\"}" "{{instance}} npu {{domain}}")
          ];
          unit = "hertz";
        })
        (timeseries {
          title = "Throttles";
          description = "Firmware PM-timer ticks per second spent in each throttle condition. Zero means the counter is not advancing.";
          targets = [
            (target "rate(amd_smu_throttle_residency_ticks_total{instance=~\"${p}\"}[$__rate_interval])" "{{instance}} {{reason}}")
          ];
          unit = "short";
          min = 0;
        })
      ];
    }
    {
      title = "Fabric IO";
      panels = [
        (timeseries {
          title = "DRAM";
          targets = [
            (target "amd_smu_dram_bandwidth_bytes_per_second{instance=~\"${p}\"}" "{{instance}} {{direction}}")
          ];
          unit = "Bps";
          min = 0;
        })
        (timeseries {
          title = "NVMe";
          targets = [
            (target "rate(node_disk_read_bytes_total{device=~\"nvme.*\",instance=~\"${p}\"}[$__rate_interval])" "{{instance}} {{device}} read")
            (target "rate(node_disk_written_bytes_total{device=~\"nvme.*\",instance=~\"${p}\"}[$__rate_interval])" "{{instance}} {{device}} write")
          ];
          unit = "Bps";
        })
        (timeseries {
          title = "InfiniBand";
          description = "RDMA throughput on the ConnectX fabric, read from the HCA port data counters. Netdev byte counters miss RDMA entirely, so this uses node_infiniband_port_data_*.";
          targets = [
            (target "8 * rate(node_infiniband_port_data_received_bytes_total{device=~\"${fabricHcaPattern}\",instance=~\"${p}\"}[$__rate_interval])" "{{instance}} {{device}} rx")
            (target "8 * rate(node_infiniband_port_data_transmitted_bytes_total{device=~\"${fabricHcaPattern}\",instance=~\"${p}\"}[$__rate_interval])" "{{instance}} {{device}} tx")
          ];
          unit = "bps";
        })
        (timeseries {
          title = "USB4";
          description = "Thunderbolt/USB4 RDMA mesh link health (count of ports in state ACTIVE). The thunderbolt-ibverbs module exposes no data counters, so byte-level throughput is not available here yet.";
          targets = [
            (target "count by (instance) (node_infiniband_state_id{device=~\"usb4_rdma.*\",instance=~\"${p}\"} == 4)" "{{instance}} active links")
          ];
          unit = "short";
          min = 0;
        })
        (timeseries {
          title = "Ethernet";
          targets = [
            (target "8 * rate(node_network_receive_bytes_total{device=~\"${lanDevicePattern}\",instance=~\"${p}\"}[$__rate_interval])" "{{instance}} {{device}} rx")
            (target "8 * rate(node_network_transmit_bytes_total{device=~\"${lanDevicePattern}\",instance=~\"${p}\"}[$__rate_interval])" "{{instance}} {{device}} tx")
          ];
          unit = "bps";
        })
      ];
    }
    {
      title = "vLLM";
      lines = [
        {
          height = 4;
          panels = [
            (stat {
              title = "Engines Up";
              targets = [ (target "sum(up{${v}})" "engines") ];
              decimals = 0;
              thresholds = [
                {
                  color = "text";
                  value = null;
                }
                {
                  color = "green";
                  value = 1;
                }
              ];
            })
            (stat {
              title = "Serving";
              targets = [
                (target "group by (model_name, instance) (vllm:num_requests_running{${v}})" "{{model_name}} on {{instance}}")
              ];
              textMode = "name";
              noValue = "none";
              colorMode = "none";
              graphMode = "none";
            })
            (stat {
              title = "Generation Rate";
              targets = [
                (target "sum(rate(vllm:generation_tokens_total{${v}}[$__rate_interval]))" "tok/s")
              ];
              unit = "short";
              decimals = 1;
              noValue = "idle";
            })
            (stat {
              title = "Requests In Flight";
              targets = [
                (target "sum(vllm:num_requests_running{${v}}) + sum(vllm:num_requests_waiting{${v}})" "requests")
              ];
              decimals = 0;
              noValue = "idle";
            })
          ];
        }
        {
          panels = [
            (vllmSeries {
              title = "Token Throughput";
              targets = [
                (target "sum by (instance, model_name) (rate(vllm:prompt_tokens_total{${v}}[$__rate_interval]))" "{{instance}} {{model_name}} prompt")
                (target "sum by (instance, model_name) (rate(vllm:generation_tokens_total{${v}}[$__rate_interval]))" "{{instance}} {{model_name}} generation")
              ];
              unit = "short";
              description = "Prompt and generation tokens per second. Gaps mean no vLLM engine was running.";
            })
            (vllmSeries {
              title = "Requests";
              targets = [
                (target "sum by (instance) (vllm:num_requests_running{${v}})" "{{instance}} running")
                (target "sum by (instance) (vllm:num_requests_waiting{${v}})" "{{instance}} waiting")
              ];
            })
            (vllmSeries {
              title = "KV Cache Usage";
              targets = [
                (target "100 * max by (instance, model_name) (vllm:kv_cache_usage_perc{${v}})" "{{instance}} {{model_name}}")
              ];
              unit = "percent";
              max = 100;
            })
          ];
        }
        {
          panels = [
            (vllmSeries {
              title = "Time To First Token";
              targets = [
                (target (quantile "0.50" "time_to_first_token_seconds") "{{instance}} {{model_name}} p50")
                (target (quantile "0.95" "time_to_first_token_seconds") "{{instance}} {{model_name}} p95")
              ];
              unit = "s";
            })
            (vllmSeries {
              title = "Inter-Token Latency";
              targets = [
                (target (quantile "0.50" "inter_token_latency_seconds") "{{instance}} {{model_name}} p50")
                (target (quantile "0.95" "inter_token_latency_seconds") "{{instance}} {{model_name}} p95")
              ];
              unit = "s";
            })
            (vllmSeries {
              title = "Request Queue Time";
              targets = [
                (target (quantile "0.95" "request_queue_time_seconds") "{{instance}} {{model_name}} p95")
              ];
              unit = "s";
              description = "p95 time requests spend queued before the engine starts them. Sustained growth means the cluster is saturated.";
            })
          ];
        }
      ];
    }
  ];
}
