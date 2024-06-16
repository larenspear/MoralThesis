#!/usr/bin/env ruby

#Runs .txt file of shell commands in order, async

# Check if the filename is provided as an argument
if ARGV.length != 1
  puts "Usage: #{$0} <filename>"
  exit 1
end

filename = ARGV[0]

# Check if the file exists
unless File.exist?(filename)
  puts "File not found: #{filename}"
  exit 1
end

# Read the file line by line and execute each line as a shell command
File.foreach(filename) do |line|
  command = line.strip
  next if command.empty? || command.start_with?('#') # Skip empty lines and comments
  
  puts "Executing: #{command}"
  system(command)
  
  if $?.exitstatus != 0
    puts "Command failed: #{command}"
    exit 1
  end
end

puts "All commands executed successfully."

