@echo off
:: Script para compilar desde Developer Command Prompt, para usar, abrir la consola de developer de VS, cambiar a esta carpeta y lanzar el bat

:: Opción de configuración: Release 
set CONFIG=Release

echo Compilando la solucion en modo %CONFIG%...
MSBuild "..\SortedCBR.sln" /p:Configuration=%CONFIG% /m

echo Compilacion finalizada.

