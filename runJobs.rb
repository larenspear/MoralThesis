#!/usr/bin/env ruby

#Usage: pass in .txt file
#first line: arguments
#2nd onwards: values for each argument at that position

commands_file = ARGV[0]

unless File.exist?(commands_file)
  puts("File not found: #{commands_file}")
  exit 1
end

File.open(commands_file, "r") do |file|
  labels = file.gets
  labels = labels.split

  file.each do |line|
    line.strip!
    next if line.empty? || line.start_with?("#")
    fields = line.split
  
    cmd_str = "python3 experiment.py"
    labels.each_with_index do |flag, index|
      cmd_str += " --#{flag} #{fields[index]}"
    end
    system cmd_str
  end
end

